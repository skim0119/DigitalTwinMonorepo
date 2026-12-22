#include "frame.hpp"
#include <cerrno>
#include <cstdio>
#include <chrono>
#include <iostream>
#include <memory>
#include <libmotioncapture/optitrack.h>
#include <libmotioncapture/vrpn.h>

int main(int argc, char** argv) {
  const bool cloud = argc == 5 && std::string(argv[4]) == "--cloud";
  if (argc != 3 && argc != 4 && !cloud) {
    std::cerr << "Usage: stream-mocap HOST CONNECTED_DATAGRAM_FD [NATNET_INTERFACE_IP [--cloud]]\n";
    return 2;
  }
  const int fd = std::stoi(argv[2]);
  std::unique_ptr<libmotioncapture::MotionCapture> source;
  if (argc >= 4)
    source = std::make_unique<libmotioncapture::MotionCaptureOptitrack>(argv[1], argv[3]);
  else
    source = std::make_unique<libmotioncapture::MotionCaptureVrpn>(argv[1]);
  stream_mocap::Frame frame;
  uint64_t seq = 0;
  while (true) {
    source->waitForNextFrame();
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    const auto stamp = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
    if (cloud) {
      frame.pack_cloud(++seq, stamp, source->pointCloud());
    } else {
      const auto& bodies = source->rigidBodies();
      if (bodies.empty()) continue;
      frame.pack(++seq, stamp, bodies);
    }
    if (!frame.send_to(fd) && errno != EAGAIN && errno != EWOULDBLOCK) {
      std::perror("stream-mocap send");
      return 1;
    }
  }
}
