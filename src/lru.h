#pragma once
#include <chrono>
#include <cstddef>
#include <future>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

// LRU cache of shared_ptr values keyed by string. Not synchronized.
template <typename V>
class LruCache {
   public:
    explicit LruCache(size_t limit) : limit_(limit) {}

    std::shared_ptr<V> find(const std::string& key) {
        auto it = entries_.find(key);
        if (it == entries_.end()) return nullptr;
        order_.splice(order_.begin(), order_, it->second.second);
        return it->second.first;
    }

    // Returns the existing entry if the key is already present.
    std::shared_ptr<V> insert(const std::string& key, std::shared_ptr<V> value) {
        if (auto existing = find(key)) return existing;
        order_.push_front(key);
        try {
            entries_.emplace(key, std::make_pair(value, order_.begin()));
        } catch (...) {
            order_.pop_front();
            throw;
        }
        evict();
        return value;
    }

    // 0 disables eviction.
    void set_limit(size_t limit) {
        limit_ = limit;
        evict();
    }
    size_t size() const { return entries_.size(); }
    void clear() {
        entries_.clear();
        order_.clear();
    }

   private:
    void evict() {
        if (limit_ == 0) return;
        while (entries_.size() > limit_) {
            entries_.erase(order_.back());
            order_.pop_back();
        }
    }

    using Order = std::list<std::string>;  // front = most recently used
    size_t limit_;
    Order order_;
    std::unordered_map<std::string, std::pair<std::shared_ptr<V>, Order::iterator>> entries_;
};

struct CacheStats {
    size_t hits = 0, builds = 0, joined = 0;
    double build_seconds = 0;
};

// Share one in-flight build per key. A failed build wakes every waiter and
// leaves the key available for retry. Other keys can compile concurrently.
template <class V>
class BuildCache {
    using Value = std::shared_ptr<V>;
    using Future = std::shared_future<Value>;
    mutable std::mutex mutex_;
    LruCache<V> complete_;
    std::unordered_map<std::string, Future> pending_;
    CacheStats stats_;

   public:
    explicit BuildCache(size_t limit) : complete_(limit) {}
    template <class Build>
    Value get(const std::string& key, Build build) {
        std::unique_lock lock(mutex_);
        if (auto hit = complete_.find(key)) {
            ++stats_.hits;
            return hit;
        }
        auto it = pending_.find(key);
        if (it != pending_.end()) {
            ++stats_.joined;
            auto future = it->second;
            lock.unlock();
            return future.get();
        }
        std::promise<Value> promise;
        pending_.emplace(key, promise.get_future().share());
        ++stats_.builds;
        lock.unlock();
        auto start = std::chrono::steady_clock::now();
        try {
            auto result = build();
            lock.lock();
            stats_.build_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            complete_.insert(key, result);
            pending_.erase(key);
            promise.set_value(result);
            return result;
        } catch (...) {
            if (!lock.owns_lock()) lock.lock();
            pending_.erase(key);
            promise.set_exception(std::current_exception());
            throw;
        }
    }
    void set_limit(size_t n) {
        std::lock_guard lock(mutex_);
        complete_.set_limit(n);
    }
    void clear() {
        std::lock_guard lock(mutex_);
        complete_.clear();
    }
    size_t size() const {
        std::lock_guard lock(mutex_);
        return complete_.size();
    }
    CacheStats stats() const {
        std::lock_guard lock(mutex_);
        return stats_;
    }
};
