"""Compare the same third-person views on a Brick, including active framebuffer writes."""
import argparse
import fcntl
import mmap
import struct
import time

from stellar.handheld import Camera, Ocean, bottom_height


def benchmark(frames):
    cases = (("surface idle", 8, .8, False), ("surface moving", 8, .8, True),
             ("beach moving", -18, 5.6, True), ("shallows moving", 4, -1.3, True),
             ("shelf idle", 17, -3.5, False), ("shelf moving", 17, -3.5, True),
             ("offshore moving", 49, -6.0, True))
    with open("/dev/fb0", "r+b", buffering=0) as fb:
        def geometry():
            return struct.unpack_from("=13I", fcntl.ioctl(fb, 0x4600, bytes(160)))
        width, height, _, virtual_height, *_ = geometry()
        with open("/sys/class/graphics/fb0/stride") as source:
            stride = int(source.read())
        if stride != 4*width:
            raise RuntimeError("Benchmark expects the Brick's packed framebuffer")
        with mmap.mmap(fb.fileno(), stride*virtual_height, access=mmap.ACCESS_WRITE) as display:
            for name, x, y, moving in cases:
                internal = 128 if moving else 192
                ocean = Ocean(internal, round(internal*height/width))
                ocean.camera = Camera(x=x, height=y)
                ocean.third_person = True
                ocean.walking = moving
                previous = None
                for i in range(frames + 5):
                    if i == 5:
                        start = time.monotonic()
                    t = i*.085
                    camera = ocean.camera
                    if moving:
                        camera.z = -12 + i*.18
                        camera.yaw = .003*i
                    camera.constrain()
                    pose = (x, camera.z, camera.yaw, 0, camera.height, 0)
                    if previous is not None:
                        ocean.trail.advance(t, previous, pose, bottom_height)
                    previous = pose
                    raw = ocean.framebuffer_bytes(t, (width, height))
                    left, top = geometry()[4:6]
                    offset = top*stride + left*4
                    display[offset:offset+len(raw)] = raw
                fps = frames/(time.monotonic()-start)
                print(f"{name:16} {fps:5.2f} FPS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=50)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    benchmark(args.frames)
