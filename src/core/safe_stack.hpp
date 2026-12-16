#ifndef GPG_FILTER_SAFE_STACK_HPP_
#define GPG_FILTER_SAFE_STACK_HPP_

#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>
#include <utility>

// Bounded thread-safe queue/stack with clean deadlock-free shutdown.
template <typename T>
class SafeStack {
private:
    using size_type = typename std::deque<T>::size_type;

    std::deque<T> stack_;
    size_type max_size_;
    bool closed_ = false;

    mutable std::mutex mutex_;
    std::condition_variable cond_var_push_;
    std::condition_variable cond_var_pop_;

public:
    explicit SafeStack(size_type size) : max_size_(size > 0 ? size : 1) {}

    SafeStack(const SafeStack &) = delete;
    SafeStack &operator=(const SafeStack &) = delete;

    // Constructs T outside the lock, then pushes unless closed.
    // Returns false if the queue was closed before push could complete.
    template <typename... Args>
    bool emplace(Args &&...args) {
        T instance(std::forward<Args>(args)...);

        std::unique_lock<std::mutex> lock(mutex_);
        cond_var_push_.wait(lock, [this] { return closed_ || stack_.size() < max_size_; });
        if (closed_)
            return false;

        stack_.emplace_back(std::move(instance));
        lock.unlock();
        cond_var_pop_.notify_one();
        return true;
    }

    // Pops an item, or returns std::nullopt if closed and empty.
    std::optional<T> pop() {
        std::unique_lock<std::mutex> lock(mutex_);
        cond_var_pop_.wait(lock, [this] { return closed_ || !stack_.empty(); });
        if (stack_.empty())
            return std::nullopt;

        T ret(std::move(stack_.back()));
        stack_.pop_back();
        lock.unlock();
        cond_var_push_.notify_one();
        return ret;
    }

    // Marks closed, drops buffered items, and wakes all blocked producers/consumers.
    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closed_ = true;
            stack_.clear();
        }
        cond_var_push_.notify_all();
        cond_var_pop_.notify_all();
    }

    bool empty() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return stack_.empty();
    }

    bool full() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return stack_.size() >= max_size_;
    }

    bool is_closed() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return closed_;
    }
};

#endif
