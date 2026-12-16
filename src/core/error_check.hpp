#ifndef GPG_FILTER_ERROR_CHECK_HPP_
#define GPG_FILTER_ERROR_CHECK_HPP_

#include <stdexcept>
#include <string>

template <typename ErrorT>
inline void error_wrapper(
        const char *func,
        ErrorT code,
        ErrorT good_code,
        const char *(*strerror)(ErrorT) = nullptr) {
    if (code != good_code) {
        std::string what = std::string(func) + " failed";
        if (strerror) {
            const char *msg = strerror(code);
            if (msg)
                what += std::string(": ") + msg;
        }
        throw std::runtime_error(what);
    }
}

#define NULLABLE_CALL(func, ...) error_wrapper<bool>(#func, ((func)(__VA_ARGS__)) != nullptr, true)
#define DIE_ON_ERR(cond) error_wrapper<bool>("assertion " #cond, static_cast<bool>(cond), true)

#endif
