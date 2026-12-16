#ifndef GPG_FILTER_PLATFORM_COMPAT_HPP_
#define GPG_FILTER_PLATFORM_COMPAT_HPP_

// Minimal header-only portability layer for the POSIX-only pieces of the host:
// executable directory discovery, dynamic library loading, exclusive 0600 file creation,
// stdout TTY detection, umask and file privacy checks.
//
// POSIX (Linux)  : /proc/self/exe, dlopen/dlsym/dlclose, open(O_CREAT|O_EXCL, 0600)
// macOS          : _NSGetExecutablePath, dlopen family, same file API
// Windows        : GetModuleFileNameA, LoadLibraryA/GetProcAddress/FreeLibrary, CreateFileA
//                  with an owner-only DACL (POSIX mode bits do not exist on Windows).
//
// Paths on Windows use the ANSI API (GetModuleFileNameA etc.); non-ASCII executable paths are
// therefore not supported by this basic layer.

#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  if defined(_MSC_VER)
#    pragma comment(lib, "advapi32.lib")
#  endif
#  include <aclapi.h>
#  include <fcntl.h>
#  include <io.h>
#  include <sys/stat.h>
#else
#  include <dlfcn.h>
#  include <dirent.h>
#  include <fcntl.h>
#  include <signal.h>
#  include <sys/resource.h>
#  include <sys/stat.h>
#  include <sys/types.h>
#  include <unistd.h>
#  if defined(__APPLE__)
#    include <mach-o/dyld.h>
#  endif
#endif

namespace platform_compat {

namespace detail {

inline std::string errno_message(int error_number) {
    return std::string(std::strerror(error_number));
}

#if defined(_WIN32)

inline std::string win32_error_message(DWORD code) {
    char *buffer = nullptr;
    const DWORD flags = FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
                        FORMAT_MESSAGE_IGNORE_INSERTS;
    const DWORD length = ::FormatMessageA(
            flags, nullptr, code, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
            reinterpret_cast<LPSTR>(&buffer), 0, nullptr);
    std::string message;
    if (length != 0 && buffer)
        message.assign(buffer, length);
    if (buffer)
        ::LocalFree(buffer);
    while (!message.empty() &&
           (message.back() == '\r' || message.back() == '\n' ||
            message.back() == ' ' || message.back() == '\t'))
        message.pop_back();
    if (message.empty())
        message = "Win32 error " + std::to_string(static_cast<unsigned long>(code));
    return message;
}

inline std::string win32_last_error() {
    return win32_error_message(::GetLastError());
}

// Copy of the current process token's user SID (owner identity for DACL construction/checks).
inline std::vector<BYTE> current_user_sid() {
    HANDLE token = nullptr;
    if (!::OpenProcessToken(::GetCurrentProcess(), TOKEN_QUERY, &token))
        throw std::runtime_error("OpenProcessToken failed: " + win32_last_error());
    struct TokenGuard {
        HANDLE handle;
        ~TokenGuard() {
            if (handle)
                ::CloseHandle(handle);
        }
    } guard{token};

    DWORD size = 0;
    ::GetTokenInformation(token, TokenUser, nullptr, 0, &size);
    if (size == 0)
        throw std::runtime_error("GetTokenInformation(TokenUser) failed: " + win32_last_error());
    std::vector<BYTE> buffer(size);
    if (!::GetTokenInformation(token, TokenUser, buffer.data(), size, &size))
        throw std::runtime_error("GetTokenInformation(TokenUser) failed: " + win32_last_error());

    const TOKEN_USER *user = reinterpret_cast<const TOKEN_USER *>(buffer.data());
    const DWORD sid_size = ::GetLengthSid(user->User.Sid);
    std::vector<BYTE> sid(sid_size);
    if (!::CopySid(sid_size, sid.data(), user->User.Sid))
        throw std::runtime_error("CopySid failed: " + win32_last_error());
    return sid;
}

// True when every ACCESS_ALLOWED ACE of the path's DACL names the current user. A NULL/invalid
// DACL means no protection at all. Throws std::runtime_error when the token or DACL cannot be
// queried (callers turn that into `false`).
inline bool win32_dacl_is_owner_only(const std::string &path, bool want_directory) {
    const DWORD attributes = ::GetFileAttributesA(path.c_str());
    if (attributes == INVALID_FILE_ATTRIBUTES)
        return false;
    if (((attributes & FILE_ATTRIBUTE_DIRECTORY) != 0) != want_directory)
        return false;

    const DWORD flags =
            FILE_ATTRIBUTE_NORMAL | (want_directory ? FILE_FLAG_BACKUP_SEMANTICS : 0);
    const HANDLE handle =
            ::CreateFileA(path.c_str(), READ_CONTROL,
                          FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                          OPEN_EXISTING, flags, nullptr);
    if (handle == INVALID_HANDLE_VALUE)
        return false;

    PSECURITY_DESCRIPTOR descriptor = nullptr;
    PACL dacl = nullptr;
    const DWORD status = ::GetSecurityInfo(handle, SE_FILE_OBJECT, DACL_SECURITY_INFORMATION,
                                           nullptr, nullptr, &dacl, nullptr, &descriptor);
    ::CloseHandle(handle);
    struct DescriptorGuard {
        PSECURITY_DESCRIPTOR descriptor;
        ~DescriptorGuard() {
            if (descriptor)
                ::LocalFree(descriptor);
        }
    } guard{descriptor};
    if (status != ERROR_SUCCESS || dacl == nullptr || !::IsValidAcl(dacl))
        return false; // NULL/invalid DACL means no protection at all.

    const std::vector<BYTE> owner_sid = current_user_sid();
    for (DWORD i = 0; i < dacl->AceCount; i++) {
        LPVOID ace_pointer = nullptr;
        if (!::GetAce(dacl, i, &ace_pointer))
            return false;
        const ACE_HEADER *header = static_cast<const ACE_HEADER *>(ace_pointer);
        if (header->AceType != ACCESS_ALLOWED_ACE_TYPE)
            continue; // deny ACEs and unsupported ACE types do not widen access
        const ACCESS_ALLOWED_ACE *allow = static_cast<const ACCESS_ALLOWED_ACE *>(ace_pointer);
        const PSID sid = const_cast<DWORD *>(&allow->SidStart);
        if (!::EqualSid(sid, const_cast<BYTE *>(owner_sid.data())))
            return false;
    }
    return true;
}

#endif // _WIN32

} // namespace detail

// Absolute path of the running executable (canonicalized where the platform allows it).
inline std::string executable_path() {
#if defined(_WIN32)
    std::vector<char> buffer(MAX_PATH);
    for (;;) {
        const DWORD length = ::GetModuleFileNameA(
                nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (length == 0)
            throw std::runtime_error("GetModuleFileNameA failed: " + detail::win32_last_error());
        if (length < buffer.size())
            return std::string(buffer.data(), length);
        if (buffer.size() >= 32768)
            throw std::runtime_error("GetModuleFileNameA: executable path exceeds 32767 characters");
        buffer.resize(buffer.size() * 2);
    }
#else
#  if defined(__APPLE__)
    uint32_t size = 0;
    ::_NSGetExecutablePath(nullptr, &size);
    std::vector<char> buffer(size != 0 ? size : 1);
    if (::_NSGetExecutablePath(buffer.data(), &size) != 0)
        throw std::runtime_error("_NSGetExecutablePath failed");
    const std::string raw(buffer.data());
#  else
    std::vector<char> buffer(256);
    for (;;) {
        const ssize_t length =
                ::readlink("/proc/self/exe", buffer.data(), buffer.size());
        if (length < 0)
            throw std::runtime_error("readlink(/proc/self/exe) failed: " +
                                     detail::errno_message(errno));
        if (static_cast<size_t>(length) < buffer.size()) {
            buffer.resize(static_cast<size_t>(length));
            break;
        }
        if (buffer.size() >= (size_t{1} << 20))
            throw std::runtime_error("readlink(/proc/self/exe): path exceeds 1 MiB");
        buffer.resize(buffer.size() * 2);
    }
    const std::string raw(buffer.data(), buffer.size());
#  endif
    char *resolved = ::realpath(raw.c_str(), nullptr);
    if (!resolved)
        return raw;
    std::string result(resolved);
    std::free(resolved);
    return result;
#endif
}

// Directory containing the running executable (no trailing separator, "." if the path has none).
inline std::string executable_dir() {
    const std::string path = executable_path();
    const size_t separator = path.find_last_of("/\\");
    if (separator == std::string::npos)
        return ".";
#if defined(_WIN32)
    // "C:\app.exe" -> "C:\" rather than "C:".
    if (separator == 2 && path.size() > 2 && path[1] == ':')
        return path.substr(0, 3);
#endif
    if (separator == 0)
        return "/";
    return path.substr(0, separator);
}

// Native shared-library suffix: ".dylib" (macOS), ".so" (Linux), ".dll" (Windows).
inline const char *dynamic_library_suffix() noexcept {
#if defined(_WIN32)
    return ".dll";
#elif defined(__APPLE__)
    return ".dylib";
#else
    return ".so";
#endif
}

// Native shared-library name prefix/suffix: "lib<stem>.so" (Linux), "lib<stem>.dylib" (macOS),
// "<stem>.dll" (Windows).
inline const char *dynamic_library_prefix() noexcept {
#if defined(_WIN32)
    return "";
#else
    return "lib";
#endif
}

// RAII owner of a dynamic library handle. Movable, not copyable; open()/symbol() throw
// std::runtime_error with the platform error text, close() never throws.
class DynamicLibrary {
public:
    DynamicLibrary() noexcept = default;

    explicit DynamicLibrary(const std::string &path) {
        open(path);
    }

    ~DynamicLibrary() noexcept {
        close();
    }

    DynamicLibrary(const DynamicLibrary &) = delete;
    DynamicLibrary &operator=(const DynamicLibrary &) = delete;

    DynamicLibrary(DynamicLibrary &&other) noexcept
        : handle_(other.handle_), path_(std::move(other.path_)) {
        other.handle_ = nullptr;
    }

    DynamicLibrary &operator=(DynamicLibrary &&other) noexcept {
        if (this != &other) {
            close();
            handle_ = other.handle_;
            path_ = std::move(other.path_);
            other.handle_ = nullptr;
        }
        return *this;
    }

    void open(const std::string &path) {
        close();
#if defined(_WIN32)
        const HMODULE handle = ::LoadLibraryA(path.c_str());
        if (!handle)
            throw std::runtime_error("LoadLibraryA('" + path + "') failed: " +
                                     detail::win32_last_error());
        handle_ = reinterpret_cast<void *>(handle);
#else
        ::dlerror(); // clear any stale error before dlopen
        void *handle = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            const char *error = ::dlerror();
            throw std::runtime_error("dlopen('" + path + "') failed: " +
                                     (error ? error : "unknown dlopen error"));
        }
        handle_ = handle;
#endif
        path_ = path;
    }

    void close() noexcept {
        if (!handle_)
            return;
#if defined(_WIN32)
        ::FreeLibrary(reinterpret_cast<HMODULE>(handle_));
#else
        ::dlclose(handle_);
#endif
        handle_ = nullptr;
        path_.clear();
    }

    bool is_open() const noexcept {
        return handle_ != nullptr;
    }

    const std::string &path() const noexcept {
        return path_;
    }

    // Forget the handle without closing it. Used for plugin modules that must stay loaded for the
    // whole process (a runner's vtable lives in the module even after the registry is rescanned).
    void *release() noexcept {
        void *handle = handle_;
        handle_ = nullptr;
        path_.clear();
        return handle;
    }

    // Resolve a symbol; throws if the library is closed or the symbol is missing.
    void *symbol(const char *name) const {
        if (!handle_)
            throw std::logic_error("DynamicLibrary::symbol() called on a closed library");
#if defined(_WIN32)
        const FARPROC address = ::GetProcAddress(reinterpret_cast<HMODULE>(handle_), name);
        if (!address)
            throw std::runtime_error(std::string("GetProcAddress('") + name + "') failed: " +
                                     detail::win32_last_error());
        return reinterpret_cast<void *>(address);
#else
        ::dlerror(); // clear any stale error before dlsym
        void *address = ::dlsym(handle_, name);
        const char *error = ::dlerror();
        if (error)
            throw std::runtime_error(std::string("dlsym('") + name + "') failed: " + error);
        return address;
#endif
    }

    // Resolve a symbol or return nullptr when it is absent (and, on POSIX, when it was null).
    void *try_symbol(const char *name) const noexcept {
        if (!handle_)
            return nullptr;
#if defined(_WIN32)
        return reinterpret_cast<void *>(::GetProcAddress(reinterpret_cast<HMODULE>(handle_), name));
#else
        ::dlerror();
        void *address = ::dlsym(handle_, name);
        return ::dlerror() ? nullptr : address;
#endif
    }

private:
    void *handle_ = nullptr;
    std::string path_;
};

// Create a new file exclusively (fails if the path already exists) and return its descriptor.
// POSIX: mode 0600 with O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC (O_EXCL also refuses symlinks).
// Windows: CREATE_NEW with a DACL that grants the current user only (no group/other access),
//          returned as a CRT file descriptor.
// Returns -1 with `already_exists = true` when the path exists; throws std::runtime_error for
// every other failure.
inline int try_create_exclusive_0600(const std::string &path, bool &already_exists) {
    already_exists = false;
#if defined(_WIN32)
    const std::vector<BYTE> sid = detail::current_user_sid();
    const DWORD sid_size = ::GetLengthSid(const_cast<BYTE *>(sid.data()));
    const DWORD ace_size =
            static_cast<DWORD>(sizeof(ACCESS_ALLOWED_ACE) - sizeof(DWORD)) + sid_size;

    std::vector<BYTE> acl_storage(sizeof(ACL) + ace_size);
    PACL acl = reinterpret_cast<PACL>(acl_storage.data());
    if (!::InitializeAcl(acl, static_cast<DWORD>(acl_storage.size()), ACL_REVISION))
        throw std::runtime_error("InitializeAcl failed: " + detail::win32_last_error());
    if (!::AddAccessAllowedAce(acl, ACL_REVISION,
                               FILE_GENERIC_READ | FILE_GENERIC_WRITE | DELETE,
                               const_cast<BYTE *>(sid.data())))
        throw std::runtime_error("AddAccessAllowedAce failed: " + detail::win32_last_error());

    SECURITY_DESCRIPTOR descriptor;
    if (!::InitializeSecurityDescriptor(&descriptor, SECURITY_DESCRIPTOR_REVISION))
        throw std::runtime_error("InitializeSecurityDescriptor failed: " +
                                 detail::win32_last_error());
    if (!::SetSecurityDescriptorDacl(&descriptor, TRUE, acl, FALSE))
        throw std::runtime_error("SetSecurityDescriptorDacl failed: " +
                                 detail::win32_last_error());
    // Keep the owner-only DACL from being widened by ACEs inherited from the parent directory.
    if (!::SetSecurityDescriptorControl(&descriptor, SE_DACL_PROTECTED, SE_DACL_PROTECTED))
        throw std::runtime_error("SetSecurityDescriptorControl failed: " +
                                 detail::win32_last_error());

    SECURITY_ATTRIBUTES attributes{};
    attributes.nLength = sizeof(attributes);
    attributes.lpSecurityDescriptor = &descriptor;
    attributes.bInheritHandle = FALSE;

    const HANDLE handle =
            ::CreateFileA(path.c_str(), GENERIC_WRITE, 0, &attributes, CREATE_NEW,
                          FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        const DWORD error = ::GetLastError();
        if (error == ERROR_FILE_EXISTS || error == ERROR_ALREADY_EXISTS) {
            already_exists = true;
            return -1;
        }
        throw std::runtime_error("CreateFileA('" + path + "', CREATE_NEW) failed: " +
                                 detail::win32_error_message(error));
    }

    const int fd = ::_open_osfhandle(reinterpret_cast<std::intptr_t>(handle),
                                     _O_WRONLY | _O_BINARY);
    if (fd == -1) {
        const int error_number = errno;
        ::CloseHandle(handle);
        throw std::runtime_error("_open_osfhandle failed: " +
                                 detail::errno_message(error_number));
    }
    return fd;
#else
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) {
        const int error_number = errno;
        if (error_number == EEXIST) {
            already_exists = true;
            return -1;
        }
        throw std::runtime_error("open('" + path +
                                 "', O_WRONLY|O_CREAT|O_EXCL, 0600) failed: " +
                                 detail::errno_message(error_number));
    }
    return fd;
#endif
}

// open_exclusive_0600() variant that reports an existing path through std::runtime_error.
inline int open_exclusive_0600(const std::string &path) {
    bool already_exists = false;
    const int fd = try_create_exclusive_0600(path, already_exists);
    if (fd >= 0)
        return fd;
    throw std::runtime_error("file already exists: '" + path + "'");
}

// Write all bytes; retries short writes (and EINTR on POSIX). Throws on failure.
inline void write_fd(int fd, const void *data, size_t size) {
    const unsigned char *cursor = static_cast<const unsigned char *>(data);
    size_t remaining = size;
    while (remaining > 0) {
        const size_t chunk = remaining > (size_t{1} << 30) ? (size_t{1} << 30) : remaining;
        std::ptrdiff_t written = 0;
#if defined(_WIN32)
        const int result = ::_write(fd, cursor, static_cast<unsigned int>(chunk));
        if (result < 0)
            throw std::runtime_error("write failed: " + detail::errno_message(errno));
        written = result;
#else
        const ssize_t result = ::write(fd, cursor, chunk);
        if (result < 0) {
            if (errno == EINTR)
                continue;
            throw std::runtime_error("write failed: " + detail::errno_message(errno));
        }
        written = result;
#endif
        if (written == 0)
            throw std::runtime_error("write returned 0 before all bytes were written");
        cursor += static_cast<size_t>(written);
        remaining -= static_cast<size_t>(written);
    }
}

// Close a descriptor returned by open_exclusive_0600 (or any CRT/OS descriptor).
// Returns the underlying close status; never throws.
inline int close_fd(int fd) noexcept {
#if defined(_WIN32)
    return ::_close(fd);
#else
    return ::close(fd);
#endif
}

// Remove a file. Returns true when the path no longer exists (missing path counts as success);
// never throws.
inline bool unlink_file(const std::string &path) noexcept {
#if defined(_WIN32)
    if (::DeleteFileA(path.c_str()))
        return true;
    const DWORD error = ::GetLastError();
    return error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND;
#else
    if (::unlink(path.c_str()) == 0)
        return true;
    return errno == ENOENT;
#endif
}

// True when stdout is an interactive terminal (enable in-place progress rendering).
inline bool isatty_stdout() noexcept {
#if defined(_WIN32)
    return ::_isatty(::_fileno(stdout)) != 0;
#else
    return ::isatty(STDOUT_FILENO) != 0;
#endif
}

// Set the process umask to 0077 (owner-only new files) and return the previous mask.
// Windows has no umask; this is a no-op returning 0.
inline unsigned umask_0077() noexcept {
#if defined(_WIN32)
    return 0;
#else
    return static_cast<unsigned>(::umask(0077));
#endif
}

// True when the path is a regular file with no group/other access (POSIX mode bits) or, on
// Windows, when its DACL grants access only to the current user. Missing paths and directories
// return false; never throws.
inline bool is_file_private(const std::string &path) noexcept {
#if defined(_WIN32)
    try {
        return detail::win32_dacl_is_owner_only(path, false);
    } catch (...) {
        return false;
    }
#else
    struct stat status {};
    if (::lstat(path.c_str(), &status) != 0)
        return false;
    if (!S_ISREG(status.st_mode))
        return false;
    return (status.st_mode & (S_IRWXG | S_IRWXO)) == 0;
#endif
}

// Directory counterpart of is_file_private(): no group/other access on POSIX, owner-only DACL on
// Windows. Missing paths and non-directories return false; never throws.
inline bool is_directory_private(const std::string &path) noexcept {
#if defined(_WIN32)
    try {
        return detail::win32_dacl_is_owner_only(path, true);
    } catch (...) {
        return false;
    }
#else
    struct stat status {};
    if (::stat(path.c_str(), &status) != 0)
        return false;
    if (!S_ISDIR(status.st_mode))
        return false;
    return (status.st_mode & (S_IRWXG | S_IRWXO)) == 0;
#endif
}

// Followed-path status (POSIX stat: symlinks are resolved). On failure `exists` stays false and
// `error` carries the platform message. `permission_bits` is only meaningful on POSIX; Windows
// has no mode bits, so callers there use is_file_private()/is_directory_private() (DACL) instead.
struct PathStatus {
    bool exists = false;
    bool is_regular = false;
    bool is_directory = false;
    std::uint64_t size = 0;
    bool permission_bits_known = false;
    unsigned permission_bits = 0;
    std::string error;
};

inline PathStatus path_status(const std::string &path) {
    PathStatus status;
#if defined(_WIN32)
    WIN32_FILE_ATTRIBUTE_DATA data{};
    if (!::GetFileAttributesExA(path.c_str(), GetFileExInfoStandard, &data)) {
        status.error = detail::win32_last_error();
        return status;
    }
    status.exists = true;
    status.is_directory = (data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
    status.is_regular = !status.is_directory;
    status.size = (static_cast<std::uint64_t>(data.nFileSizeHigh) << 32) |
                  static_cast<std::uint64_t>(data.nFileSizeLow);
#else
    struct stat data {};
    if (::stat(path.c_str(), &data) != 0) {
        status.error = detail::errno_message(errno);
        return status;
    }
    status.exists = true;
    status.is_regular = S_ISREG(data.st_mode);
    status.is_directory = S_ISDIR(data.st_mode);
    status.size = status.is_regular ? static_cast<std::uint64_t>(data.st_size) : 0;
    status.permission_bits = static_cast<unsigned>(data.st_mode & 0777);
    status.permission_bits_known = true;
#endif
    return status;
}

// Flush a descriptor to stable storage. POSIX fsync() failures that only mean "this filesystem
// does not support it" (EINVAL) or "read-only filesystem" (EROFS) are treated as success, exactly
// like the previous inline code. `errno` is preserved on a real failure.
inline bool sync_fd(int fd) noexcept {
#if defined(_WIN32)
    return ::_commit(fd) == 0;
#else
    if (::fsync(fd) == 0)
        return true;
    return errno == EINVAL || errno == EROFS;
#endif
}

// Install one handler for SIGINT and SIGTERM (interactive Ctrl+C and a polite kill work alike).
// Windows has no sigaction(); std::signal() delivers Ctrl+C as SIGINT. Returns false when the
// platform rejects either registration.
inline bool install_signal_handlers(void (*handler)(int)) noexcept {
#if defined(_WIN32)
    return std::signal(SIGINT, handler) != SIG_ERR &&
           std::signal(SIGTERM, handler) != SIG_ERR;
#else
    struct sigaction action {};
    action.sa_handler = handler;
    sigemptyset(&action.sa_mask);
    action.sa_flags = 0;
    return ::sigaction(SIGINT, &action, nullptr) == 0 &&
           ::sigaction(SIGTERM, &action, nullptr) == 0;
#endif
}

// Disable core dumps so generated secret keys never end up in a crash dump. No-op on Windows
// (WER dumps are configured machine-wide, not per process).
inline void disable_core_dumps() noexcept {
#if !defined(_WIN32)
    struct rlimit limit {0, 0};
    (void)::setrlimit(RLIMIT_CORE, &limit);
#endif
}

// Process id (unique per-pid temporary file names).
inline unsigned long process_id() noexcept {
#if defined(_WIN32)
    return static_cast<unsigned long>(::GetCurrentProcessId());
#else
    return static_cast<unsigned long>(::getpid());
#endif
}

// Platform temporary directory without a trailing separator.
inline std::string temp_directory() {
#if defined(_WIN32)
    char buffer[MAX_PATH + 1] = {};
    const DWORD length = ::GetTempPathA(MAX_PATH + 1, buffer);
    if (length > 0 && length <= MAX_PATH) {
        std::string dir(buffer, length);
        while (!dir.empty() && (dir.back() == '\\' || dir.back() == '/'))
            dir.pop_back();
        if (!dir.empty())
            return dir;
    }
#else
    const char *tmp = std::getenv("TMPDIR");
    if (tmp && *tmp) {
        std::string dir(tmp);
        while (!dir.empty() && dir.back() == '/')
            dir.pop_back();
        if (!dir.empty())
            return dir;
    }
    return "/tmp";
#endif
    return ".";
}

// Join two path components with the platform separator (no-op when `dir` already ends with one).
inline std::string join_path(const std::string &dir, const std::string &name) {
    if (dir.empty())
        return name;
    if (dir.back() == '/' || dir.back() == '\\')
        return dir + name;
#if defined(_WIN32)
    return dir + "\\" + name;
#else
    return dir + "/" + name;
#endif
}

// Canonicalized absolute path (realpath on POSIX, GetFullPathNameA on Windows). Returns the
// input unchanged when it cannot be resolved; never throws for a missing path.
inline std::string canonical_path(const std::string &path) {
#if defined(_WIN32)
    std::vector<char> buffer(MAX_PATH);
    for (;;) {
        const DWORD length =
                ::GetFullPathNameA(path.c_str(), static_cast<DWORD>(buffer.size()),
                                   buffer.data(), nullptr);
        if (length == 0)
            return path;
        if (length < buffer.size())
            return std::string(buffer.data(), length);
        buffer.resize(static_cast<size_t>(length) + 1);
    }
#else
    char *resolved = ::realpath(path.c_str(), nullptr);
    if (!resolved)
        return path;
    std::string result(resolved);
    std::free(resolved);
    return result;
#endif
}

// Names of the entries directly inside `dir` (no paths, "." and ".." and subdirectories
// excluded). A missing or unreadable directory yields an empty vector; optional plugins are
// probed by several directories, so absence is not an error.
inline std::vector<std::string> directory_entries(const std::string &dir) {
    std::vector<std::string> entries;
#if defined(_WIN32)
    WIN32_FIND_DATAA data{};
    const HANDLE handle = ::FindFirstFileA(join_path(dir, "*").c_str(), &data);
    if (handle == INVALID_HANDLE_VALUE)
        return entries;
    do {
        if ((data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0)
            continue;
        entries.emplace_back(data.cFileName);
    } while (::FindNextFileA(handle, &data));
    ::FindClose(handle);
#else
    DIR *stream = ::opendir(dir.c_str());
    if (!stream)
        return entries;
    while (dirent *entry = ::readdir(stream)) {
        if (std::strcmp(entry->d_name, ".") == 0 || std::strcmp(entry->d_name, "..") == 0)
            continue;
#if defined(__APPLE__) || defined(__linux__) || defined(__FreeBSD__) || defined(__OpenBSD__)
        // Keep regular files and symlinks to them; skip directories and special files.
        if (entry->d_type != DT_UNKNOWN && entry->d_type != DT_REG && entry->d_type != DT_LNK)
            continue;
#endif
        entries.emplace_back(entry->d_name);
    }
    ::closedir(stream);
#endif
    return entries;
}

// Quote one argument for the platform shell used by popen_write(): single quotes for /bin/sh,
// double quotes for cmd.exe. Paths/command fragments built by this program contain no newlines
// or quotes, so this is a delimiter/space guard rather than a general-purpose escaper.
inline std::string shell_quote(const std::string &arg) {
#if defined(_WIN32)
    return "\"" + arg + "\"";
#else
    std::string out = "'";
    for (char c : arg) {
        if (c == '\'')
            out += "'\\''";
        else
            out.push_back(c);
    }
    out.push_back('\'');
    return out;
#endif
}

// Pipe handle for writing to a child process' stdin (popen/_popen). pclose_stream() reaps it.
inline FILE *popen_write(const std::string &command) {
#if defined(_WIN32)
    return ::_popen(command.c_str(), "w");
#else
    return ::popen(command.c_str(), "w");
#endif
}

inline int pclose_stream(FILE *stream) noexcept {
#if defined(_WIN32)
    return ::_pclose(stream);
#else
    return ::pclose(stream);
#endif
}

} // namespace platform_compat

#endif // _PLATFORM_COMPAT_HPP_
