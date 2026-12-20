# StellarFishery 交接文档

写于 2026-12-20。面向接手这个仓库的人（或下一个 AI 会话）。

## 0. 一句话现状

- 桌面 Vulkan 版在本机（Intel 核显）能跑、验收通过；**TRIMUI Brick Pro（TG4040）上跑的是 CPU 手持版**，因为设备 PowerVR 的 Vulkan 驱动读回数据会崩。
- 手持版已经具备：第三人称小人/棕榈海岸/海洋生物、七页作业菜单（建模/存储/编辑/变换/光照/漫游/记录）、OBJ 导入导出、颜色选择器、数字键盘、文件浏览器、录制/播放/截图、摇杆放置模型。
- 当前分支 `feat/brick-menu`，基线 `origin/codex/camera-motion-performance`（44b0772），**本地领先 4 个提交，未 push**（按约定等用户明确说推）。
- 设备实测约 **5.8–6.1 fps**（1024×768，纯 CPU）；35 个单测通过（`unittest tests.test_scene tests.test_handheld tests.test_coast_species`）。

## 1. 分支与提交

| 分支 | 说明 |
| --- | --- |
| `feat/brick-menu` | **当前工作分支**，基于 `origin/codex/camera-motion-performance`，领先 4 个提交 |
| `origin/codex/camera-motion-performance` | 手持版最新基线：第三人称小人、棕榈、海岸、海洋生物、`moving_ocean` 降分辨率机制 |
| `main` | 集成分支，只有较早的 Brick 帧缓冲版本；**没有**小人和树，不要基于它写手持功能 |
| `feature`、`refactor/structure` | 已并入 main 的旧分支，可忽略 |
| `feat/handheld-performance` | 上一轮误基于旧分支的菜单版本（缺小人和树），保留作对照，不要合并 |

当前分支的 4 个提交（从旧到新）：

```
285b3fd Rebase the handheld menu onto the third-person coast build
2d74b0d Fix the menu crash and input drift, add editors and quick keys
feda9fd Keep full stick throw and start with an empty scene
7a5ee0f Place new primitives with the sticks, start empty, raise the camera
```

提交历史里有一个**教训**：从旧基线改手持版会覆盖掉设备上新版本的小人/树（设备文件带时间戳备份，可用 `adb pull` 找回）。任何手持改动都必须先 `git log --all -- stellar/handheld.py` 确认基线。

remote：`origin` 的 fetch 走 HTTPS，**push 走 SSH**（`git@github.com:everlastingfarewell/StellarFishery.git`，本机 key 属 `shuanyuanoops`）。GitHub 已不支持密码认证。

## 2. 怎么跑

### 桌面（本机）

```fish
cd ~/programs_mine/graph_project/StellarFishery
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements-gui.txt
. tools/env.sh                 # 只有系统缺 Vulkan ICD 时才需要，设置 VK_DRIVER_FILES
./run.sh                       # = python -m examples.demo
```

- 本机驱动：`~/.local/vulkan-intel`（无 sudo 安装的 Intel Mesa Vulkan 驱动，版本跟系统 mesa 绑定；升级 mesa 后重跑 `tools/setup-vulkan-icd.sh`）。
- 可选：`sudo pacman -S vulkan-intel` 后不再需要 `tools/env.sh`。
- 按键：左键按下→松开打水面；右键拖动旋转视角；中键上下拖缩放；WASD 移动；Q/E 转太阳；1/2 无风/小风；G 涌浪。
- 验收：`python -m tests.test_acceptance`、`python -m tests.test_ocean_acceptance`（耗时几分钟；会重写 `captures/`）。

### 设备（TRIMUI Brick Pro / TG4040）

设备当前已连（`adb devices` 有 `5c000c8997418961c9d`）。开机后在设备上：

```fish
adb shell /mnt/UDISK/Apps/StellarFishery/launch.sh
```

或手动：

```fish
adb shell 'cd /opt/stellar && PYTHONPATH=/opt/stellar:/opt/stellar/vendor OPENBLAS_NUM_THREADS=1 ./python/bin/python3 -m stellar.handheld'
```

- 运行时在 `/opt/stellar/python`（CPython 3.13.18 aarch64）和 `/opt/stellar/vendor`（numpy/Pillow 等）；启动脚本在 `/mnt/UDISK/Apps/StellarFishery/launch.sh`。
- 部署：`tools/deploy-brick.sh`（会推送 `stellar/*.py`、`stellar/*.png`、启动器；运行时已存在时跳过下载）。当前设备上的 `stellar/` 是手动 `adb push` 的，和仓库一致。
- 启动器 `launch.sh` 会 `cd /opt/stellar`，设 `PYTHONPATH` 和 `OPENBLAS_NUM_THREADS=1`，然后 `python3 -m stellar.handheld`。
- `/mnt/UDISK` 是 FAT（插电脑能拷文件）；`/opt/stellar` 在可写 overlay（1.9G，剩余约 1.7G）。

## 3. 设备事实与坑（重要）

| 事项 | 事实 |
| --- | --- |
| 芯片 | Allwinner A133P（sun50iw10）+ **PowerVR GE8300**，4×Cortex-A53，1GB 内存 |
| 系统 | Tina Linux 4.9.191，glibc 2.33，无 Python、无可用 opkg 源；屏幕 1024×768，`/dev/fb0` 32 位 |
| Vulkan | 有 loader `/usr/lib/libvulkan.so` 和驱动 `libVK_IMG.so`；**任何 host readback（map / read_texture）首次调用即 SIGSEGV**，所以桌面 Vulkan 渲染路径在设备上不可用，改走 CPU 手持版 |
| 按键 | `js0`：**304=B、305=A、307=Y、308=X**、310=L1、311=R1、314=SELECT、315=START、316=MODE、317/318 未用 |
| 十字键 | `ABS_HAT0X/Y`（16/17），**上 = 负 hat-y** |
| 摇杆 | 左：`ABS_X/Y`（0/1）；右：本机是 `ABS_Z/RZ`（2/5），旧代码写死 RX/RY（3/4）导致“只有左摇杆能用”；现在按**轴变化量**自动选对 |
| 扳机 | 轴 2/5 **静止在 -32767**；不能把绝对值当活动量，否则视角自己转。只有精确 ±32767 才当“无输入” |
| 满推 | 摇杆满推读数是 **32760**，不能按 >31000 归零（之前就是因为这个满推变 0，走动一卡一卡） |
| 默认场景 | **启动为空**；`存储 → 恢复示例` 才加 6 个基本体。新物体放在相机前 3.5m，放置时强制第一人称，确认后静止渲染 |
| 小人 | 是 PIL 画的 **32px sprite（2 帧行走循环）**，不是 3D 模型，不需要外部素材；棕榈/海洋生物在 `stellar/coast.py` |
| 第三人称相机 | 在人物上方 1.35m、向后 3m、略俯视（`camera.pitch - 0.10`），能看到脚和沙滩 |

## 4. 输入与菜单状态机

优先级（最上层先消费）：**数字键盘 / 颜色选择 / 文本键盘 > 文件浏览器 > 菜单 > 放置状态 > 漫游**。

- 漫游：左摇杆走、右摇杆看、L1/R1 升降、**Y 切第三人称**、A 或 START 开菜单。
- 菜单：十字键上下选（4 行滚动）、左右翻页、A 确认、X/B 关闭；参数行 A 进入“步长调整”（上下改值、左右改步长），**再按 A 弹数字键盘**。
- 编辑：颜色项 A → 颜色列表；数字项只用数字键盘（数字、小数点、BS、OK，拒绝非数字/第二个小数点）。X/B 关闭键盘时若数值合法会自动提交。
- 浏览器：上下选、**右进入子目录**、左回上级、A 进入/选择、X 关闭；非目录时显示“没有下一级了”。
- 放置（建模页选基本体按 A）：左摇杆 X/Y 移动、右摇杆左右旋转/上下前后移动、A 放下、X 取消、Y 仍切小人；放置时自动第一人称。
- 快捷：**F1 录制开/停**，**F2 截屏**；SELECT/MODE 退出程序。
- 建模页六个基本体、七页菜单项与作业 7 项的对应见 `docs/handheld.md`。

## 5. 代码结构

```
stellar/
  config.py      网格常量（N=128, DX=0.125, DT=0.4*DX/3, MASS）与路径
  platform.py    Vulkan 设备请求、着色器模块、平台能力（data/platform.npy）
  simulation.py  GPU 高度场（桌面 Vulkan）
  spectrum.py    JONSWAP + FFT（桌面）
  renderer.py    桌面水面/光学/泡沫
  mesh.py        clipmap 网格
  handheld.py    手持 CPU 渲染 + `run()` 主循环（fb0 / js0）
  waves.py       手持 FFT 用的波谱种子
  coast.py       棕榈、沙滩、海洋生物、第三人称 sprite
  app.py         App：七个菜单页、录制器、帧合成、文件/放置逻辑
  menu.py        四行滚动菜单与调整态
  overlay.py     菜单/键盘/浏览器/颜色面板绘制（缓存）
  keyboard.py    文本键盘、数字键盘、颜色 Choice、文件 Browser
  input.py       Pad：命名按键、十字键/摇杆导航、右摇杆自动检测
  scene.py       基本体网格、材质（程序纹理）、变换、光源、场景
  raster.py      画家算法平面着色 + 地面椭圆影子
  objio.py       OBJ + MTL 导入导出
tests/           test_scene / test_handheld / test_coast_species / test_acceptance / test_ocean_acceptance
tools/           deploy-brick.sh、brick-app/、bake-caustics.py、bench-brick.py、brick_probe.py、build-spv.py、env.sh、setup-vulkan-icd.sh
docs/            handheld.md、brick.md、milestone1.md、ocean.md、plan.en.md
shaders/ spv/ data/ captures/   着色器、预编译 SPIR-V、字节码、录屏
```

其他：

- 光照 = Lambert + Blinn-Phong + 环境光（方向太阳光 + 可编辑点光），逐面片（flat）着色；**没有 z-buffer**，手持用画家算法，桌面 Vulkan 才有真深度缓冲。
- 手持渲染内部 192×144，最近邻放大到 1024×768。
- 桌面版特性：Fresnel、屏幕空间反射/折射、Beer–Lambert 水深吸收、波峰透光、持久泡沫（见 `docs/ocean.md`）。
- 目标设备不实现碰撞；模型是静态世界坐标，不走物理。
- 设备上没有 VS Code Server（无 node、1G 内存），编辑都在笔记本；SSH 走 ADB 端口转发：`adb forward tcp:2222 tcp:22`，然后 `ssh -p 2222 root@127.0.0.1`（设备 root 密码是固件默认 `tina`）。`tools/adb-ssh.sh` 这个便捷脚本只在 `feat/handheld-performance` 分支有，当前分支没有。

## 6. 存储与输出路径

设备上 `/mnt/UDISK/Apps/StellarFishery`：

- `shot-NNN.png` 截图
- `scene.obj` / `scene.mtl` 导出
- `record.webp` 录制的动画
- `*.obj` 放进去后在“浏览导入 OBJ”里可选

## 7. 性能现状与下一步

设备实测：

- `python3 -m stellar.handheld --frames 10`：**5.8 fps**（render 约 152 ms/帧，fb 上传约 3.8 ms/帧）。
- 占时大头（早期分段数据，见 `docs/handheld.md`）：岸线/海床求交 ~116ms、水面帧 ~84ms、场景多边形 ~41ms、放大 ~31ms、fb 上传 ~4ms。
- 已知下一步（尚未做）：
  1. 岸线求交降到 1/4 分辨率（岸线平滑，肉眼几乎看不出）；
  2. 水面内部降到 160×120，叠加层保持全尺寸；
  3. 把原分支的 `moving_ocean`（移动时用 128 宽 Ocean，静止用 192）接回新的 `run()`/`App.frame()`——当前循环没用它，这是耗时的关键（慢在相机一动的 `update_view`）。
  4. 之后才考虑跳帧或降低显示分辨率。
- 已知体验问题：**帧率低导致视角/移动手感差**（即使输入 bug 已修，6 fps 仍发涩）；第三人称在小人正后 3m，模型在前 3.5m 时会被小人挡住（放置模式已强制第一人称）；系统 UI `trimui_osdd` 和我们的 `/dev/fb0` 直写会互相覆盖，退出/系统重绘时屏幕会跳回主界面，没有解决（需要独占 fb 或走系统场景切换，有风险，未做）。

## 8. 测试与验证

```fish
# 单元测试（当前分支应全过，35 项）
PYTHONPATH=. .venv/bin/python -m unittest tests.test_scene tests.test_handheld tests.test_coast_species

# 桌面 Vulkan 物理自检（应输出 -0.023575 m 左右）
. tools/env.sh
.venv/bin/python -c "from tests.test_acceptance import verify_contacts; print(verify_contacts())"
```

设备侧手动冒烟（已做过）：

```fish
adb shell "cd /opt/stellar && PYTHONPATH=/opt/stellar:/opt/stellar/vendor OPENBLAS_NUM_THREADS=1 ./python/bin/python3 -m stellar.handheld --frames 10"
```

曾在此前会话里做过：空场景→选立方体按 A→左摇杆/右摇杆移动→A 确认，设备返回 `objects 1 pos [0.15, 0.49, -8.5]`；六种基本体全部能加；颜色列表和数字键盘能改材质；35 个单测通过（`test_scene` 12、`test_handheld` 13、`test_coast_species` 10）。

## 9. 待办 / 悬而未决

- [ ] **未 push**：`feat/brick-menu`（领先 4 个提交）需要用户明确说“推”后再 `git push -u origin feat/brick-menu`。
- [ ] 设备上手试一遍新配键位与放置模式（A 开菜单/确认、X/B 关闭、Y 小人、右摇杆；关键：视角乱转的 bug 已修，但需真人确认）。
- [ ] 帧率优化（优先把 `moving_ocean` 接回主循环）。
- [ ] 屏幕跳回主界面（系统 UI 抢占 fb）待决定方案。
- [ ] 设备上现在 `tools/deploy-brick.sh` 已改为推送所有 `stellar/*.py`、`*.png`；如果从旧分支操作，会漏推菜单/场景新模块，先用 `git status` + `git log` 确认在 `feat/brick-menu`。
- [ ] `docs/handheld.md` 的性能数字是早期分段数据，和最新一次 `--frames 10` 的 152ms/帧口径不同，注意区分。

## 10. 规则与习惯

- **未经用户明确说“推送”，不要 git push；只本地 commit。**
- 机器人/用户交互：用户要求讲解先给大纲并定义变量、禁止碎片化；Web 界面不渲染 LaTeX，用纯文本/代码块。
- 不覆盖设备上的用户数据；改动前看设备上 `handheld.py.before-*` 备份（`adb shell ls /opt/stellar/stellar`）。
- 设备时钟不可信（显示 1970/长 uptime），截图文件名用 `shot-000` 递增，不依赖墙钟。
- 设备当前仅通过 ADB（U 线）连；校园 Wi-Fi 客户端隔离导致 ping/SSH 不通，手机热点可绕开。
