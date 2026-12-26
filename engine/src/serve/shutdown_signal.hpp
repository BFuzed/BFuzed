#pragma once
// An orderly stop of a server process (the engine, or the server in front of it): Ctrl+C, Ctrl+Break, closing the console, logging off or shutting down (Windows),
// SIGINT / SIGTERM / SIGHUP (POSIX). The handler only says so; the server's own thread, which waits for it, winds down (the prompt cache reaches the disk),
// then calls shutdown_finished(). Without a handler these events end the process at once, with nothing written.
namespace bfuzed {
void install_shutdown_handlers();   // once, early
bool shutdown_requested();          // a signal arrived, or request_shutdown() was called
bool shutdown_asked();              // by the user, at the keys or with a signal: asked once more, the process ends at once
void wait_for_shutdown();           // until then; any number of threads, and nothing runs meanwhile
void request_shutdown();            // the same from code (POST /v1/shutdown)
// The server has stopped: a handler that holds the process back (the console is closing; Windows ends the process a few seconds after the handler returns)
// may return now.
void shutdown_finished();

}  // namespace bfuzed
