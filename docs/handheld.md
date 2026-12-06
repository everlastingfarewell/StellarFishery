# Handheld app: menu, controls and the assignment checklist

The Brick build runs `python3 -m stellar.handheld` from `/opt/stellar` and paints
into `/dev/fb0`. Everything is CPU numpy; the PowerVR Vulkan driver on this
device cannot read results back (see [brick.md](brick.md)).

## Controls

| State | Input | Action |
| --- | --- | --- |
| roaming | left stick | walk over the water plane |
| roaming | right stick | look around (yaw / pitch, ±1.2 rad) |
| roaming | L1 / R1 | lower / raise the camera |
| roaming | Y | toggle the third-person avatar |
| roaming | A or START | open the menu |
| menu | D-pad up / down | move the highlight (4 rows visible, wraps) |
| menu | D-pad left / right | previous / next page |
| menu | A | confirm; on a parameter row it enters adjust mode |
| menu | X or B | close the menu / leave adjust mode |
| adjust | up / down | change the value by one step |
| adjust | left / right | step size ÷2 or ×2 |
| adjust | A / X | back to the row list |
| 建模 | A on a primitive | place it: left stick moves left/right and up/down, right stick turns it and moves it forward/back, A keeps it, X removes it, Y still toggles the avatar |
| menu | A on a parameter | adjust with up/down; A again opens the numeric keypad |
| menu | A on 材质颜色 | colour list (up/down, A applies, X closes) |
| keyboard | D-pad / A | move and type |
| keyboard | X or B | close the keyboard (the menu stays open) |
| browser | D-pad / A / left / X | move, enter or pick, go to parent, close |
| any | F1 | start/stop recording (shortcut) |
| any | F2 | screenshot (shortcut) |
| any | SELECT or MODE | quit |

Button codes reported by `/dev/input/js0` do **not** follow the Linux names on
this device: **304 = B**, **305 = A**, **307 = Y**, **308 = X**, 310 = L1,
311 = R1, 314 = SELECT, 315 = START, 316 = MODE. The D-pad is `ABS_HAT0X/Y`
(16/17) with **up = negative hat-y**. The left stick is `ABS_X/Y` (0/1); the
right stick has been seen on both `ABS_RX/RY` (3/4) and `ABS_Z/RZ` (2/5), so
the app picks the pair that is actually moving.

## Menu pages (assignment checklist)

| Page | Items | Requirement |
| --- | --- | --- |
| 1 建模 | 立方体 / 球体 / 圆柱 / 圆锥 / 棱柱 / 棱台 | six primitives; the scene starts empty, each new object is placed with the sticks, 恢复示例 adds the sample set |
| 2 存储 | 浏览导入 OBJ / 选择目录 / 导出 OBJ / 清空 / 恢复示例 | OBJ + MTL round trip, folder picker |
| 3 编辑 | 材质颜色（选择列表）/ 金属度 / 粗糙度 / 纹理样式 | material editing; numbers accept digits and one dot only |
| 4 变换 | 移动 X/Y/Z / 旋转 Y / 缩放 / 重置 | translate, rotate, scale |
| 5 光照 | 光源 X/Y/Z / 光强 / 颜色 / 太阳方向 | editable point light plus sun |
| 6 漫游 | 放大 / 缩小 / 左移 / 右移 / 环绕左 / 环绕右 / 适配选中 | zoom, pan, orbit, zoom to fit |
| 7 记录 | 录制 / 播放 / 保存动画 / 截屏 | frame recording, playback, WebP export, PNG |

Files live in `/mnt/UDISK/Apps/StellarFishery` (the FAT partition that shows up
when the device is plugged into a computer):

- `shot-NNN.png` - screenshots written by the 截屏 item
- `scene.obj` and `scene.mtl` - the export target
- `record.webp` - the recorded animation
- `*.obj` - anything dropped here appears in the 导入 OBJ row

Rendering is 192 × 144 internal, nearest-upscaled to 1024 × 768, with the scene
rasterized as flat-shaded polygons in the same projection as the water. The
menu panel is cached and only repainted when its state changes.

## Performance on the TG4040

Measured on the device, 1024 × 768 output:

| Stage | ms |
| --- | --- |
| Water/land/sky frame (camera still) | 84 |
| Camera view update (shore/seabed rays) | 116 |
| Scene rasterizer (6 primitives) | 41 |
| Upscale 192×144 → 1024×768 | 31 |
| Menu overlay (cached) | 8 |
| Framebuffer upload | 4 |

A roaming frame is therefore about 270 ms (≈4 fps), a still frame about 120 ms.
The bottleneck is numpy overhead on the four Cortex-A53 cores, not the GPU
(which is unused). Next steps, in order of payoff:

1. Move the shore/seabed intersection to a quarter-resolution grid (the
   boundary is smooth, so upsampling is invisible) - expect 116 → ~30 ms.
2. Render the water at 160 × 120 and keep the overlay at full size - expect
   84 → ~55 ms.
3. Render the scene pass only every other frame while the camera moves.
4. Only then consider lower display resolution or skipping frames.
