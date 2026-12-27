#include "serve/http_sys.h"

#include "core/power_throttling.h"

#include <http.h>

#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <string_view>
#include <system_error>
#include <thread>

namespace infernix::serve {
namespace {

using Request = httplib::Request;
using Response = httplib::Response;

// The listener owns a single idle deadline. POSTs hold activity through the
// last SSE send. While a timer is armed, extending it needs no wakeup.
class IdlePower {
    using Clock = std::chrono::steady_clock;
    static constexpr auto delay = std::chrono::minutes(3);
    std::mutex mutex_;
    std::condition_variable changed_;
    std::size_t active_ = 0;
    std::optional<Clock::time_point> deadline_;
    ProcessEfficiencyMode efficiency_;
    bool stopped_ = false;

public:
    struct Activity {
        explicit Activity(IdlePower& power) : owner(power) {
            std::lock_guard lock(owner.mutex_);
            if (owner.active_++ == 0) { owner.efficiency_.restore(); }
        }
        ~Activity() {
            std::lock_guard lock(owner.mutex_);
            if (--owner.active_ == 0) {
                const bool parked = !owner.deadline_;
                owner.deadline_ = Clock::now() + delay;
                if (parked) { owner.changed_.notify_one(); }
            }
        }
        Activity(const Activity&) = delete;
        Activity& operator=(const Activity&) = delete;
        IdlePower& owner;
    };

    void wait_for_stop() {
        std::unique_lock lock(mutex_);
        deadline_ = Clock::now() + delay;
        while (!stopped_) {
            const auto due = *deadline_;
            if (Clock::now() < due) {
                changed_.wait_until(lock, due);
                continue;
            }
            // If a long stream crossed the deadline, wait for its completion.
            // Otherwise stay idle until a new group of requests finishes.
            if (active_ == 0) { efficiency_.enter(); }
            deadline_.reset();
            changed_.wait(lock, [this] { return stopped_ || deadline_.has_value(); });
        }
    }

    void stop() noexcept {
        std::lock_guard lock(mutex_);
        stopped_ = true;
        efficiency_.restore();
        changed_.notify_one();
    }
};

// The native queue supplies the standard headers by index and extension
// headers by name. Preserve duplicate extensions for session validation.
constexpr const char* header_names[] = {
    "Cache-Control", "Connection", "Date", "Keep-Alive", "Pragma", "Trailer",
    "Transfer-Encoding", "Upgrade", "Via", "Warning", "Allow", "Content-Length",
    "Content-Type", "Content-Encoding", "Content-Language", "Content-Location",
    "Content-MD5", "Content-Range", "Expires", "Last-Modified", "Accept",
    "Accept-Charset", "Accept-Encoding", "Accept-Language", "Authorization",
    "Cookie", "Expect", "From", "Host", "If-Match", "If-Modified-Since",
    "If-None-Match", "If-Range", "If-Unmodified-Since", "Max-Forwards",
    "Proxy-Authorization", "Referer", "Range", "TE", "Translate", "User-Agent"};
static_assert(std::size(header_names) == HttpHeaderRequestMaximum);

void translate_headers(const HTTP_REQUEST& raw, Request& req) {
    switch (raw.Verb) {
    case HttpVerbGET: req.method = "GET"; break;
    case HttpVerbHEAD: req.method = "HEAD"; break;
    case HttpVerbPOST: req.method = "POST"; break;
    case HttpVerbDELETE: req.method = "DELETE"; break;
    case HttpVerbOPTIONS: req.method = "OPTIONS"; break;
    default: break;
    }
    req.target.assign(raw.pRawUrl, raw.RawUrlLength);
    const auto q = req.target.find('?');
    req.path = httplib::decode_path_component(req.target.substr(0, q));
    if (q != std::string::npos) {
        httplib::detail::parse_query_text(req.target.substr(q + 1), req.params);
    }
    for (unsigned i = 0; i < HttpHeaderRequestMaximum; ++i) {
        const auto& h = raw.Headers.KnownHeaders[i];
        if (h.pRawValue) { req.headers.emplace(header_names[i], std::string(h.pRawValue, h.RawValueLength)); }
    }
    for (unsigned i = 0; i < raw.Headers.UnknownHeaderCount; ++i) {
        const auto& h = raw.Headers.pUnknownHeaders[i];
        req.headers.emplace(std::string(h.pName, h.NameLength), std::string(h.pRawValue, h.RawValueLength));
    }
}

// Keep disconnect observation local to this request. The low bit excludes
// this OVERLAPPED from the receive completion port. Drain before freeing it.
class Disconnect {
public:
    Disconnect(HANDLE queue, HTTP_CONNECTION_ID connection) : queue_(queue) {
        event_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!event_) { throw std::system_error(GetLastError(), std::system_category()); }
        op_.hEvent = reinterpret_cast<HANDLE>(reinterpret_cast<ULONG_PTR>(event_) | 1);
        pending_ = HttpWaitForDisconnect(queue, connection, &op_) == ERROR_IO_PENDING;
    }
    ~Disconnect() {
        if (pending_ && !closed()) {
            CancelIoEx(queue_, &op_);
            WaitForSingleObject(event_, INFINITE);
        }
        CloseHandle(event_);
    }
    bool closed() const noexcept {
        return !pending_ || WaitForSingleObject(event_, 0) == WAIT_OBJECT_0;
    }
    Disconnect(const Disconnect&) = delete;
    Disconnect& operator=(const Disconnect&) = delete;
private:
    HANDLE queue_;
    HANDLE event_;
    OVERLAPPED op_{};
    bool pending_;
};

int read_body(HANDLE queue, HTTP_REQUEST_ID id, Request& req, std::size_t limit) {
    const auto length = req.get_header_value("Content-Length");
    if (!length.empty()) {
        std::size_t n = 0;
        const auto result = std::from_chars(length.data(), length.data() + length.size(), n);
        if (result.ec == std::errc::result_out_of_range || n > limit) { return 413; }
        if (result.ec != std::errc{} || result.ptr != length.data() + length.size()) { return 400; }
    }
    std::array<char, 64 * 1024> block;
    for (;;) {
        ULONG bytes = 0;
        const auto rc = HttpReceiveRequestEntityBody(queue, id, 0, block.data(),
                                                    static_cast<ULONG>(block.size()), &bytes, nullptr);
        if (rc == ERROR_HANDLE_EOF) { return 0; }
        if (rc != NO_ERROR || bytes == 0) { return 400; }
        if (bytes > limit - req.body.size()) { return 413; }
        req.body.append(block.data(), bytes);
    }
}

HTTP_DATA_CHUNK chunk(const char* data, std::size_t size) {
    HTTP_DATA_CHUNK out{};
    out.DataChunkType = HttpDataChunkFromMemory;
    out.FromMemory.pBuffer = const_cast<char*>(data);
    out.FromMemory.BufferLength = static_cast<ULONG>(size);
    return out;
}

// HTTP.sys sends the supplied entity bytes verbatim. Use one synchronous
// scatter/gather send per SSE write, with no buffering between token events.
bool stream_body(HANDLE queue, HTTP_REQUEST_ID id, const Request& req, Response& res) {
    httplib::DataSink sink;
    bool finished = false;
    bool ok = true;
    sink.is_writable = [&] { return ok && !finished && !req.is_connection_closed(); };
    sink.write = [&](const char* data, std::size_t size) {
        if (!sink.is_writable() || size > std::numeric_limits<ULONG>::max()) { return false; }
        if (!size) { return true; }
        char prefix[24];
        auto end = std::to_chars(prefix, prefix + sizeof(prefix) - 2, size, 16).ptr;
        *end++ = '\r';
        *end++ = '\n';
        HTTP_DATA_CHUNK parts[] = {chunk(prefix, end - prefix), chunk(data, size), chunk("\r\n", 2)};
        ULONG sent = 0;
        ok = HttpSendResponseEntityBody(queue, id, HTTP_SEND_RESPONSE_FLAG_MORE_DATA, 3, parts,
                                        &sent, nullptr, 0, nullptr, nullptr) == NO_ERROR;
        return ok;
    };
    sink.done = [&] {
        if (finished || !ok) { return; }
        auto last = chunk("0\r\n\r\n", 5);
        ULONG sent = 0;
        ok = HttpSendResponseEntityBody(queue, id, 0, 1, &last, &sent, nullptr, 0, nullptr, nullptr) == NO_ERROR;
        finished = true;
    };
    res.content_provider_success_ = res.content_provider_(0, 0, sink) && finished && ok;
    return res.content_provider_success_;
}

bool send_response(HANDLE queue, HTTP_REQUEST_ID id, const Request& req, Response& res, bool disconnect) {
    HTTP_RESPONSE out{};
    out.Version = HTTP_VERSION_1_1;
    out.StatusCode = static_cast<USHORT>(res.status);
    out.pReason = httplib::status_message(res.status);
    out.ReasonLength = static_cast<USHORT>(std::strlen(out.pReason));
    const bool stream = res.is_chunked_content_provider_ && req.method != "HEAD";
    if (stream) {
        out.Headers.KnownHeaders[HttpHeaderTransferEncoding] = {7, "chunked"};
    }
    std::vector<HTTP_UNKNOWN_HEADER> extra;
    extra.reserve(res.headers.size());
    for (const auto& [name, value] : res.headers) {
        if (name.size() > USHRT_MAX || value.size() > USHRT_MAX) { return false; }
        auto n = static_cast<USHORT>(value.size());
        if (name == "Content-Type") {
            out.Headers.KnownHeaders[HttpHeaderContentType] = {n, value.data()};
        } else if (name == "Cache-Control") {
            out.Headers.KnownHeaders[HttpHeaderCacheControl] = {n, value.data()};
        } else {
            extra.push_back({static_cast<USHORT>(name.size()), n, name.data(), value.data()});
        }
    }
    out.Headers.UnknownHeaderCount = static_cast<USHORT>(extra.size());
    out.Headers.pUnknownHeaders = extra.data();
    const auto length = std::to_string(res.body.size());
    HTTP_DATA_CHUNK body{};
    if (!stream && res.status != 204) {
        out.Headers.KnownHeaders[HttpHeaderContentLength] = {static_cast<USHORT>(length.size()), length.data()};
        if (!res.body.empty() && req.method != "HEAD") {
            if (res.body.size() > std::numeric_limits<ULONG>::max()) { return false; }
            body = chunk(res.body.data(), res.body.size());
            out.EntityChunkCount = 1;
            out.pEntityChunks = &body;
        }
    }
    ULONG sent = 0;
    const ULONG flags = stream ? HTTP_SEND_RESPONSE_FLAG_MORE_DATA :
                        disconnect ? HTTP_SEND_RESPONSE_FLAG_DISCONNECT : 0;
    if (HttpSendHttpResponse(queue, id, flags, &out, nullptr, &sent, nullptr, 0, nullptr, nullptr) != NO_ERROR) {
        return false;
    }
    return !stream || stream_body(queue, id, req, res);
}

} // namespace

struct HttpSysServer::Queue {
    // One posted receive or one executing handler per worker. Completions can
    // migrate between threads, so all slots live until every worker has joined.
    struct Slot : OVERLAPPED {
        alignas(HTTP_REQUEST) std::array<unsigned char, 64 * 1024> buffer;
        HTTP_REQUEST* request() { return reinterpret_cast<HTTP_REQUEST*>(buffer.data()); }
    };
    HttpSysServer& server;
    std::vector<Slot> slots;
    const ULONG depth;
    const std::size_t limit;
    bool initialized = false;
    HTTP_SERVER_SESSION_ID session = 0;
    HTTP_URL_GROUP_ID group = 0;
    HANDLE requests = nullptr;
    HANDLE completions = nullptr;
    std::atomic<bool> stopping{false};
    std::atomic<bool> failed{false};
    IdlePower power;

    Queue(HttpSysServer& owner, std::size_t workers, std::size_t queue_limit, std::size_t body_limit)
        : server(owner), slots(workers), depth(static_cast<ULONG>(queue_limit)), limit(body_limit) {}

    ~Queue() {
        if (group) { HttpCloseUrlGroup(group); }
        if (session) { HttpCloseServerSession(session); }
        if (requests) { HttpCloseRequestQueue(requests); }
        if (completions) { CloseHandle(completions); }
        if (initialized) { HttpTerminate(HTTP_INITIALIZE_SERVER, nullptr); }
    }

    ULONG bind(int port) {
        const HTTPAPI_VERSION version = HTTPAPI_VERSION_2;
        auto rc = HttpInitialize(version, HTTP_INITIALIZE_SERVER, nullptr);
        if (rc) { return rc; }
        initialized = true;
        rc = HttpCreateServerSession(version, &session, 0);
        if (rc) { return rc; }
        rc = HttpCreateUrlGroup(session, &group, 0);
        if (rc) { return rc; }
        rc = HttpCreateRequestQueue(version, nullptr, nullptr, 0, &requests);
        if (rc) { return rc; }
        ULONG length = depth;
        rc = HttpSetRequestQueueProperty(requests, HttpServerQueueLengthProperty,
                                         &length, sizeof(length), 0, nullptr);
        if (rc) { return rc; }
        completions = CreateIoCompletionPort(requests, nullptr, 0, static_cast<DWORD>(slots.size()));
        if (!completions) { return GetLastError(); }
        HTTP_BINDING_INFO binding{};
        binding.Flags.Present = 1;
        binding.RequestQueueHandle = requests;
        rc = HttpSetUrlGroupProperty(group, HttpServerBindingProperty, &binding, sizeof(binding));
        if (rc) { return rc; }
        const auto prefix = L"http://127.0.0.1:" + std::to_wstring(port) + L"/";
        return HttpAddUrlToUrlGroup(group, prefix.c_str(), 0, 0);
    }

    void stop() noexcept {
        if (stopping.exchange(true)) { return; }
        power.stop();
        if (requests) { HttpShutdownRequestQueue(requests); }
    }

    bool handle(const HTTP_REQUEST& raw) {
        std::optional<IdlePower::Activity> activity;
        std::optional<Disconnect> peer;
        Request req;
        Response res;
        res.headers = server.defaults_;
        translate_headers(raw, req);
        req.is_connection_closed = [&] { return stopping.load() || (peer && peer->closed()); };
        bool unread = (raw.Flags & HTTP_REQUEST_FLAG_MORE_ENTITY_BODY_EXISTS) != 0;
        try {
            if (server.authorize_(req, res) != Server::HandlerResponse::Handled) {
                std::string_view method = req.method;
                if (method == "HEAD") { method = "GET"; }
                for (const auto& route : server.routes_) {
                    if (route.method != method || !route.matcher.match(req)) { continue; }
                    if (method == "POST") { activity.emplace(power); }
                    if (unread) {
                        const int error = read_body(requests, raw.RequestId, req, limit);
                        if (error) {
                            res.status = error;
                            break;
                        }
                        unread = false;
                    }
                    // Only POST handlers run cancellable work. Avoid creating
                    // and cancelling a disconnect wait for health and metrics.
                    if (activity) { peer.emplace(requests, raw.ConnectionId); }
                    route.handler(req, res);
                    if (res.status == -1) { res.status = 200; }
                    break;
                }
                if (res.status == -1) { res.status = 404; }
            }
        } catch (...) {
            server.exception_(req, res, std::current_exception());
        }
        if (res.status >= 400) { server.error_(req, res); }
        return send_response(requests, raw.RequestId, req, res, unread);
    }

    // A machine configured to accept larger headers can exceed our receive
    // buffer. Release just that request so it cannot take the listener down.
    bool rejected(Slot& slot, ULONG error) const noexcept {
        if (error == ERROR_MORE_DATA) {
            HttpCancelHttpRequest(requests, slot.request()->RequestId, nullptr);
            return true;
        }
        return error == ERROR_CONNECTION_INVALID || error == ERROR_NETNAME_DELETED ||
               error == ERROR_CONNECTION_ABORTED;
    }

    void worker(Slot* slot) noexcept {
        while (!stopping.load()) {
            *static_cast<OVERLAPPED*>(slot) = {};
            const auto rc = HttpReceiveHttpRequest(requests, HTTP_NULL_ID, 0, slot->request(),
                                                   static_cast<ULONG>(slot->buffer.size()), nullptr, slot);
            if (rc != ERROR_IO_PENDING && rc != NO_ERROR) {
                if (rejected(*slot, rc)) { continue; }
                if (!stopping.load()) {
                    std::fprintf(stderr, "HTTP.sys receive failed (%lu)\n", rc);
                    failed.store(true);
                    stop();
                }
                return;
            }
            // Even an immediate success posts a packet. Every successful post
            // consumes exactly one packet, including cancellations at shutdown.
            DWORD bytes = 0;
            ULONG_PTR key = 0;
            OVERLAPPED* op = nullptr;
            const ULONG error = GetQueuedCompletionStatus(completions, &bytes, &key, &op, INFINITE)
                                    ? NO_ERROR : GetLastError();
            if (stopping.load()) { return; }
            slot = static_cast<Slot*>(op);
            if (error && slot && rejected(*slot, error)) { continue; }
            if (!slot || error) {
                std::fprintf(stderr, "HTTP.sys completion failed (%lu)\n", error);
                failed.store(true);
                stop();
                return;
            }
            try {
                if (handle(*slot->request())) { continue; }
            } catch (const std::exception& error) {
                std::fprintf(stderr, "HTTP.sys request failed: %s\n", error.what());
            } catch (...) {}
            HttpCancelHttpRequest(requests, slot->request()->RequestId, nullptr);
        }
    }
};

HttpSysServer::HttpSysServer(std::size_t workers, std::size_t queue_limit, std::size_t body_limit)
    : queue_(std::make_unique<Queue>(*this, workers, queue_limit, body_limit)) {}

HttpSysServer::~HttpSysServer() = default;

bool HttpSysServer::bind(int port) {
    const auto rc = queue_->bind(port);
    if (rc) { std::fprintf(stderr, "HTTP.sys loopback bind failed (%lu)\n", rc); }
    return rc == NO_ERROR;
}

bool HttpSysServer::listen() {
    std::vector<std::thread> workers;
    try {
        workers.reserve(queue_->slots.size());
        for (auto& slot : queue_->slots) {
            workers.emplace_back(&Queue::worker, queue_.get(), &slot);
        }
        queue_->power.wait_for_stop();
    } catch (...) {
        stop();
        for (auto& worker : workers) { worker.join(); }
        throw;
    }
    for (auto& worker : workers) { worker.join(); }
    return !queue_->failed.load();
}

void HttpSysServer::stop() noexcept { queue_->stop(); }

} // namespace infernix::serve
