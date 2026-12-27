#pragma once

#include <httplib.h>

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace infernix::serve {

// Native Windows loopback transport. Both transports register the same handlers
// and use the same request, response, error and streaming contracts.
class HttpSysServer {
    using Server = httplib::Server;
    struct Route {
        std::string method;
        httplib::detail::RegexMatcher matcher;
        Server::Handler handler;
    };

public:
    HttpSysServer(std::size_t workers, std::size_t queue_limit, std::size_t body_limit);
    ~HttpSysServer();
    bool bind(int port);
    bool listen();
    void stop() noexcept;

    void set_default_headers(httplib::Headers headers) { defaults_ = std::move(headers); }
    void set_pre_routing_handler(Server::HandlerWithResponse fn) { authorize_ = std::move(fn); }
    void set_error_handler(Server::HandlerWithResponse fn) { error_ = std::move(fn); }
    void set_exception_handler(Server::ExceptionHandler fn) { exception_ = std::move(fn); }

    void Get(const std::string& path, Server::Handler fn) { add("GET", path, std::move(fn)); }
    void Post(const std::string& path, Server::Handler fn) { add("POST", path, std::move(fn)); }
    void Delete(const std::string& path, Server::Handler fn) { add("DELETE", path, std::move(fn)); }
    void Options(const std::string& path, Server::Handler fn) { add("OPTIONS", path, std::move(fn)); }

private:
    void add(const char* method, const std::string& path, Server::Handler fn) {
        routes_.push_back({method, httplib::detail::RegexMatcher(path), std::move(fn)});
    }
    struct Queue;
    std::unique_ptr<Queue> queue_;
    std::vector<Route> routes_;
    httplib::Headers defaults_;
    Server::HandlerWithResponse authorize_;
    Server::HandlerWithResponse error_;
    Server::ExceptionHandler exception_;
};

} // namespace infernix::serve
