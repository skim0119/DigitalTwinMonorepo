#include "frame.hpp"
#include <cerrno>
#include <cstdio>
#include <chrono>
#include <iostream>
#include <libmotioncapture/vrpn.h>

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "Usage: stream-mocap HOST CONNECTED_DATAGRAM_FD\n";
    return 2;
  }
  const int fd = std::stoi(argv[2]);
  libmotioncapture::MotionCaptureVrpn source(argv[1]);
  stream_mocap::Frame frame;
  uint64_t seq = 0;
  while (true) {
    source.waitForNextFrame();
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    const auto& bodies = source.rigidBodies();
    if (bodies.empty()) continue;
    frame.pack(++seq, std::chrono::duration_cast<std::chrono::nanoseconds>(now).count(), bodies);
    if (!frame.send_to(fd) && errno != EAGAIN && errno != EWOULDBLOCK) {
      std::perror("stream-mocap send");
      return 1;
    }
  }
}
