# StellarFishery 交接文档

更新于 2026-12-25。面向接手本仓库的队友或下一个 AI 会话。

---

## 0. 一句话现状

- **当前开发重心已切换为 PC 桌面端高精计算机图形学版本（`./run_desktop.sh`）**，暂时搁置掌机部署；掌机 WebRTC 串流版（Route B）与纯 CPU 手持版（Route A）代码均完整保留且测试全绿。
- 桌面高精版已完成 **M1–M4 全管线落地与实机 Wayland 窗口验证**：
  - **M1 核心水面**：3 级联 64×64 方向 JONSWAP GPU IFFT + 128×128 2D 阻尼波动方程接触场 + 8 级无缝 GPU Clipmap（0.125m 近景到 512m 地平线）+ 真实屏幕空间折射（防前景漏光）+ Beer-Lambert 吸收 + 36 步 SSR 反射 + 波峰 SSS + 物理 FFT 法线散度水底色散焦散 + 水下 Snell 窗口/全内反射 + 雅可比白帽与多孔细胞岸线泡沫。
  - **M2 次要沙滩**：近密远疏自适应海岸网格（岸线 0.25m 到 ±224m）+ 同步 512×512 2D 地形高度图 + 域扭曲风成沙纹微法线 + 干沙石英微面闪烁高光 + **GPU 持久动态拍岸湿沙带（Swash Zone，湿沙加深且呈 0.10 镜面反光）**。
  - **M3 全局精度**：Reversed-Z `depth32float` + 4× MSAA MRT（`rgba16float` HDR + 法线/线性深度 G-Buffer）+ 双级 1536² 级联软阴影 CSM（9-tap 旋转 Poisson PCF）+ 半分辨率 SSAO 与深度双边模糊 + 亮部 Bloom + ACES Filmic 色调映射 + **纯 NumPy 自研 Loop 细分曲面引擎（支持二面角折痕保留与 `F3` 实时 0/1/2 级切换）**。
  - **M4 画风统一**：水密侵蚀 Loop 细分礁石、连续羽状弧面棕榈树与林木（风动摇曳 + 叶片背光 SSS）、新月尾鳍流线型鱼群、带板缝木纹的栈桥/渔夫小屋、以及胡桃木+蓝钢细节的手持鱼枪与金属导线环弯曲海钓竿。
- **当前分支**：`feat/webrtc-gpu-fishery`（与 `origin/feat/webrtc-gpu-fishery` 同步于 `184aade`）；本次桌面端高精版 M1–M4 的新增/修改文件**尚未提交也未 push**（按约定等用户确认后再提交/推送）。
- **验证状态**：**59/59 项单元与 GPU 回归测试全过**；本机 Arch Wayland 下 `./run_desktop.sh --smoke-frames 20` 实机窗口 20 帧渲染与退出正常（退出码 0），1280×720 全特效连带 OpenGL Blit 实测约 **40 fps**。

---

## 1. 分支、提交与工作区状态

| 分支 | 说明 |
| --- | --- |
| `feat/webrtc-gpu-fishery` | **当前主工作分支**（`HEAD = 184aade`，已同步 `origin/feat/webrtc-gpu-fishery`） |
| `feat/brick-menu` | 同指向 `184aade` |
| `origin/codex/camera-motion-performance` | 早期手持海岸基线（`44b0772`） |
| `main` | 较早的集成分支，不要直接基于它开发 |

近期已提交历史（从新到旧）：

```text
184aade Fix 360-degree swimming turn, character heading follow, and right-stick threshold
f687a4b Add articulated 3D fisherman/diver, smooth camera, auto-swim fish fleeing, dual-stick fishing QTE, forest and coral reefs
a570f25 Pause MainUI with SIGSTOP and hold /tmp/stay_awake for flicker-free /dev/fb0
89f3371 Add Route B GPU Vulkan renderer, WebRTC Brick Pro streaming, NURBS, 3D collision and How to Fish gameplay
5a82ae6 Fix handheld projection, Z-buffer PBR rasterizer, OBJ I/O, menu editors and performance
```

当前工作区**未提交改动**（全部属于本次桌面高精版 M1–M4）：

```text
M  stellar/game.py              # fire/primary_action 增加桌面零偏瞄准参数 aim_offset
M  stellar/overlay.py           # 适配 Arch 本机中文字体 (MapleMono/Sarasa/fc-match) + QTE 面板防重叠
?? run_desktop.sh               # 桌面高精版一键启动脚本
?? shaders/desktop_ocean_sim.wgsl  # 64x64 3级联 FFT + 2D Wave PDE + 雅可比泡沫 & 湿沙包络
?? shaders/desktop_world.wgsl   # 双级 CSM + 物理天空 + 高精沙滩/湿沙 + FFT 焦散 + PBR/树叶 SSS
?? shaders/desktop_water.wgsl   # 8级 Clipmap + 微细法线 + 折射/Beer-Lambert + SSR + SSS + Snell + 细胞泡沫
?? shaders/desktop_post.wgsl    # 半分辨率 SSAO + 双边模糊 + Bloom + ACES Filmic + HUD 合成
?? stellar/subdiv.py            # 纯 NumPy 自研 Loop 细分曲面（含折痕边保护）
?? stellar/assets_hq.py         # M4 升级版棕榈树/林木/水密细分礁石/流线鱼群/鱼枪/钓竿
?? stellar/desktop_renderer.py  # 桌面 6-Pass 高精渲染器（支持离线截屏与窗口直出）
?? stellar/desktop_app.py       # 桌面交互主程序（原生 GLFW-GL Blit + WGPU 双呈现 + 8页菜单 + 玩法）
?? tests/test_desktop.py        # 桌面细分、M4 资产、Reversed-Z、GPU 渲染与交互全流程测试
?? docs/assign_requirement.md   # 课程作业要求与 40 分评分标准（用户新增，原未追踪）
```

> 远端仓库：`origin` 的 fetch 走 HTTPS，push 走 SSH（`git@github.com:everlastingfarewell/StellarFishery.git`）。

---

## 2. 怎么跑

### 2.1 桌面高精版（当前主力）

```bash
cd ~/programs_mine/graph_project/StellarFishery
./run_desktop.sh
```

常用启动参数：
- `./run_desktop.sh --width 1280 --height 720`：指定初始窗口尺寸（窗口支持实时拉伸缩放）。
- `./run_desktop.sh --present auto|gl|wgpu`：默认 `auto`；检测到 Vulkan/Metal/D3D12 时走零拷贝原生 `wgpu` swapchain，当前本机仅 OpenGL 可用时自动走原生 **GLFW + OpenGL 3.3 Core** 纹理 Blit（彻底避开 Wayland `wgpuSurfaceConfigure` panic）。
- `./run_desktop.sh --smoke-frames 20`：渲染 20 帧真实窗口画面后自动干净退出，用于冒烟验证。

**关于本机 Intel Vulkan 驱动（可选提速至 60+ fps）**：
- 本机 12 月 19 日升级了 Arch `mesa 26.3.3` 与 `libdisplay-info.so.4`，旧的 `~/.local/vulkan-intel/libvulkan_intel.so` 仍链接 `libdisplay-info.so.3`，因此当前 `wgpu` 自动回退到 Mesa OpenGL 4.6 Core（运行完全正常，约 40 fps）。
- 如需恢复零拷贝 Vulkan 呈现以获 60+ fps，可自行执行 `bash tools/setup-vulkan-icd.sh`（或 `sudo pacman -S vulkan-intel`），无需改代码，`./run_desktop.sh` 会自动识别并切换。

### 2.2 原始独立海洋物理演示（保留兼容）

```bash
./run.sh          # 运行 examples/demo.py（需要 Vulkan 驱动可用）
```

### 2.3 掌机版（暂缓，保留待最终答辩联动）

- **Route B（推荐：本机 GPU 渲染 + Go `pion/webrtc` 推流至 TrimUI Brick Pro）**：`tools/run-webrtc.sh`（驱动 `stellar/stream_host.py` + `stellar/gpu_renderer.py` + `tools/webrtc/cmd/{host-relay,brick-client}`），已通过 `SIGSTOP`/`SIGCONT` 暂停 `MainUI` 彻底解决 `/dev/fb0` 闪屏。
- **Route A（纯掌机 CPU 独立运行）**：`adb shell /mnt/UDISK/Apps/StellarFishery/launch.sh`（`stellar/handheld.py`，约 6 fps）。

---

## 3. 桌面高精渲染管线与课程评分映射

### 3.1 每帧 6-Pass 渲染流与关键变量

| Pass | 文件与入口 | 输入 / 输出 | 核心图形学算法 |
| --- | --- | --- | --- |
| **Pass 0** | `desktop_ocean_sim.wgsl` (`fft_rows`, `fft_cols`, `wave_step`, `foam_step`) | `fft_seed (3×64²)`、`bath_field (512²)`、`contacts` → `ocean_field`、`wave_state (128²)`、`foam_state (128²)` | 3 级联 64×64 JONSWAP 分离式 IFFT（256m/32m/4m + 320m 涌浪）；128×128 滚动 2D 阻尼波动方程（游动尾流/浮标/射水）；雅可比行列式白帽 + 真实 2D 岸线拍浪 + 持久湿沙包络 `wet_envelope` |
| **Pass 1** | `desktop_world.wgsl` (`csm_near_vs`, `csm_far_vs`) | 场景网格 → `csm_near_tex` (1536², 18m)、`csm_far_tex` (1536², 90m) | 纹素对齐防抖动双级联阴影贴图，含树叶风动顶点同步 |
| **Pass 2** | `desktop_world.wgsl` (`sky_vs/fs`, `opaque_vs/fs`) | CSM + `ocean_field` + `foam_state` → 4× MSAA `hdr_msaa` / `opaque_color (rgba16float)` + `opaque_gbuf (world_normal.xyz, linear_view_z)` + Reversed-Z `depth32float` | 物理 Rayleigh/Mie 大气与云层；M2 风成沙纹法线 + 石英闪点 + 动态湿沙带；实时 GPU-FFT 法线散度水底色散焦散；Cook-Torrance GGX PBR + 天空半球 IBL + 9-tap 旋转 Poisson CSM + 树叶背光 SSS |
| **Pass 3** | `desktop_post.wgsl` (`ssao_fs`, `ssao_blur_fs`, `ssao_apply_fs`) | `opaque_gbuf` → 半分辨率 `ssao_blur` → 乘算叠加至 `opaque_color` 与 `hdr_msaa` | 16 核世界空间半球 SSAO + 深度感知 5×5 双边模糊 |
| **Pass 4a/4b** | `desktop_water.wgsl` (`water_vs/fs`) + `pipe_viewmodel` | 8 级 Clipmap + `ocean_field` + `wave_state` + `foam_state` + `opaque_color` + `opaque_gbuf` → `scene_hdr (rgba16float)` | 近岸浅化衰减 + 远距能量转粗糙度抗闪烁 + 双层微细波纹法线 + 防漏光屏幕空间折射 + 精确光程 Beer-Lambert 吸收 + 36 步 SSR 反射 + Schlick Fresnel + 波峰 SSS + 水下 Snell 窗口/TIR + Voronoi 细胞泡沫；4b 独立清除深度绘制手持枪/钓竿杜绝穿模 |
| **Pass 5** | `desktop_post.wgsl` (`post_fs`) | `scene_hdr` + `hud_tex (rgba8unorm)` → 窗口输出 / 离屏纹理 | 亮部 8 核太阳辉光 Bloom + 水下暗角 + ACES Filmic 色调映射 + Gamma 2.2 + 缓存 HUD/菜单合成 |

### 3.2 与 `docs/assign_requirement.md` 40 分标准对照

- **基本要求 35 分（7 项全齐，按 `M` 打开 8 页菜单逐页演示）**：
  1. 建模：6 种基本体（立方体/球/圆柱/圆锥/可调边数多面棱柱与棱台）+ 交互放置。
  2. 存储：OBJ + MTL 文件浏览导入与自定义命名导出。
  3. 编辑：PBR 颜色/金属度/粗糙度/4 种程序纹理及密度实时编辑。
  4. 变换：XYZ 平移、XYZ 旋转、均匀/分轴缩放、重置变换。
  5. 光照：方向太阳光预设 + 点光源 XYZ 位置/颜色/光强/环境光/实时阴影开关。
  6. 漫游：Zoom In/Out、Pan、真 Orbit 环绕、Zoom To Fit（选中/全场景）、重置视角。
  7. 记录：多帧录制/回放/WebP 导出 + 无菜单高清 PNG 截图（`F8` 或菜单）。
- **高级要求加分项（满分 5 分，已超额覆盖 6 项“自己造轮子”硬核能力）**：
  1. **NURBS 曲面建模**（[nurbs.py](file:///home/520zyp/programs_mine/graph_project/StellarFishery/stellar/nurbs.py)，纯 NumPy Cox-de Boor 递推，4 种预设 + 控制点高度/权重实时交互编辑）+ **自研 Loop 细分曲面**（[subdiv.py](file:///home/520zyp/programs_mine/graph_project/StellarFishery/stellar/subdiv.py)，`F3` + `F9` 现场对比）。
  2. **实时 3D 碰撞检测**（[game.py](file:///home/520zyp/programs_mine/graph_project/StellarFishery/stellar/game.py)，滑动 AABB 碰撞，菜单可开关）。
  3. **高级光照与水面光学**：2 级 CSM 软阴影 + 物理 FFT 色散 **Caustic（焦散）** + 位移海洋 + **SSAO 环境光遮蔽** + 屏幕空间反射/折射 + ACES HDR（`F4`/`F5`/`F6` 均可现场开关对比）。
  4. **完整 3D 游戏玩法**：*How to Fish* 循环（抛竿 → 咬钩 → 拉力条 QTE → 大鱼跃出水面凌空射击双倍金币 → 烤炉烹饪料理 → 任务板交付/解锁武器 + 自动涉水游泳惊鱼 + 360° 转向）。
  5. **建筑对象表达**：渔夫小屋含墙体、带窗格反光窗、可开关铰链木门、屋顶与烟囱，加栈桥/烤炉/弹药箱/灯笼任务板。
  6. **复杂材质效果**：动态潮汐湿沙镜面反光、风成沙纹微法线与石英闪点、水线湿岩苔藓、树叶背光 SSS、金属枪械与鱼鳞微光。

---

## 4. 桌面键鼠操作与答辩热键

- **移动与视角**：`WASD` 步行/游泳（`Shift` 加速）、`Space / E` 上浮/升高、`C / Ctrl` 下潜/蹲低、**鼠标右键拖动**（或方向键）转视角、**滚轮**调视距、`V / Tab` 平滑切换第一/三人称。
- **钓鱼与捕鱼**：`1–4` 切换工具（海钓竿 / 鱼叉枪 / 霰弹枪 / 电击发射器）、**左键**抛竿或射击；进入**钓鱼 QTE** 后按住左键或 `S` 拉杆增拉力、`W` 送杆降拉力，保持指针在绿色区间内收线；**中键 / `K`** 在前方水面投放物理冲击波纹（演示 2D Wave PDE）；`F` 与营地设施互动（开门/烹饪/补弹/交任务）。
- **8 页作业菜单**：`M` 或 `Enter` 开关菜单、方向键导航/翻页、`Enter` 确认、`Esc / Backspace` 返回关闭。
- **图形学实时演示热键（强烈推荐答辩现场演示）**：
  - `F1` 切换时段光照（热带晴空 / 上午海湾 / 金色日落 / 逆光碎金）
  - `F2` 切换 64×64 FFT 海况频谱（平镜浅湾 / 热带微风 / 涌浪海湾 / 风浪大作）
  - `F3` 切换 **Loop 细分曲面等级（L0 → L1 → L2）**
  - `F4` 开关 **SSAO 环境光遮蔽**
  - `F5` 开关 **双级联 CSM 软阴影**
  - `F6` 轮换水面光学对比（全特效 / 关 SSR / 关 FFT 焦散 / 关泡沫）
  - `F7` 一键传送（海岸栈桥 ↔ 渔场营地 ↔ 水下珊瑚礁）
  - `F8` 保存无菜单高清 PNG 截图到 `shots/desktop-NNN.png`
  - `F9` 切换 **通用线框模式**（清晰展示 8 级海洋 Clipmap、自适应沙滩与 Loop 细分拓扑）
  - `F10` 隐藏/显示全部 HUD（便于录视频/纯净截屏）

---

## 5. 代码结构总览

```text
run_desktop.sh                桌面高精版启动脚本
run.sh                        早期独立海洋 demo 启动脚本
shaders/
  desktop_ocean_sim.wgsl      [M1] 64x64 3级联 FFT + 2D Wave PDE + 雅可比泡沫/湿沙计算着色器
  desktop_world.wgsl          [M1-M4] CSM + 物理天空 + 高精沙滩 + FFT 焦散 + PBR/树叶 SSS
  desktop_water.wgsl          [M1] 8级 Clipmap + 微细法线 + 折射/Beer-Lambert + SSR + SSS + Snell + 细胞泡沫
  desktop_post.wgsl           [M3] 半分辨率 SSAO + 双边模糊 + Bloom + ACES + HUD 合成
  world3d.wgsl                Route B 掌机串流版 3D 着色器
  fft.wgsl / ocean.wgsl / surface.wgsl / foam.wgsl / opaque.wgsl / wave.comp   原始海洋引擎着色器
stellar/
  desktop_app.py              桌面主程序（GLFW-GL / WGPU 双呈现 + 键鼠控制 + 8页菜单 + 热键）
  desktop_renderer.py         桌面 6-Pass 高精渲染器
  subdiv.py                   纯 NumPy Loop 细分曲面引擎（带折痕边保护）
  assets_hq.py                M4 升级版棕榈树/林木/水密礁石/流线鱼群/武器/钓竿
  app.py                      核心 App 状态机、8 页菜单、录制器、OBJ/NURBS/变换逻辑
  game.py                     How to Fish 玩法、钓鱼 QTE、鱼群惊逃、营地、3D 碰撞检测
  character.py                15 部件关节渔夫/潜水员动画与平滑第一/三人称相机
  nurbs.py                    纯 NumPy Cox-de Boor NURBS 曲面建模与实时编辑
  scene.py / objio.py / raster.py   基础网格体素、OBJ/MTL I/O、CPU 光栅器
  overlay.py / menu.py / keyboard.py   HUD/菜单/键盘/文件浏览器/QTE 绘制（含 Arch 中文字体适配）
  gpu_renderer.py / stream_host.py     Route B 掌机串流渲染与宿主
  handheld.py / coast.py / input.py    Route A 掌机 CPU 运行入口与手柄驱动
  mesh.py / waves.py / spectrum.py / simulation.py / renderer.py / config.py / platform.py  底层海洋模块
tests/
  test_desktop.py             桌面 Loop 细分、M4 资产、Reversed-Z、GPU 渲染与交互压测
  test_advanced.py            NURBS、碰撞、玩法、角色、Route B 测试
  test_scene.py / test_handheld.py / test_coast_species.py   基础核心回归测试
tools/
  env.sh / setup-vulkan-icd.sh   本机 Intel Vulkan 驱动环境脚本
  run-webrtc.sh / deploy-brick.sh / webrtc/   掌机 WebRTC 串流与部署工具
docs/
  handoff.md                  本交接文档
  assign_requirement.md       课程项目要求与评分标准
  ocean.md / plan.en.md / handheld.md / brick.md / milestone1.md   专题技术文档
```

---

## 6. 关键事实与踩过的坑（务必先看）

### 桌面端已解之坑
1. **Wayland + OpenGL 下 `rendercanvas.glfw` 会 Rust panic**：`wgpuSurfaceConfigure` 报错 `Surface does not support the adapter's queue family`。已在 `stellar/desktop_app.py` 改为自动检测：有 Vulkan/Metal/D3D12 走 `rendercanvas`，仅 OpenGL 时走原生 GLFW OpenGL 3.3 Core Blit，零依赖且兼容 Wayland/X11/Win/Mac。
2. **WGSL 禁用 `rg32float` 存储纹理与 `r32float` 渲染目标（OpenGL downlevel 限制）**：桌面所有计算着色器均改用纯 WGSL `storage buffer (array<vec4<f32>>)`，G-Buffer 使用 `rgba16float`，在 Vulkan 与 OpenGL 4.6 上表现完全一致。
3. **OpenGL 下 `polygon_mode="line"` 不生效且 `layout="auto"` 不能跨管线共享 BindGroup**：线框模式已全部改为显式 `PipelineLayout` + 通用 `line-list` 边索引缓冲，跨后端 100% 一致。
4. **Loop 细分前必须先焊接水密顶点**：`scene.py` 的 `frustum()` 是按面拆分法线的，未焊接就做法线位移会撕裂网格；`assets_hq.py` 的礁石改由闭合二十面体按方向位移再细分，彻底消除裂缝。
5. **128×128 环形缓冲滚动清零不可跳行**：否则跨区传送会在沙滩上留下交替 `wet_envelope` 暗条纹；已改为完整行/列或大位移全缓冲清零。
6. **中文字体适配**：本机 Arch 装有 `MapleMono-NF-CN` 和 `Sarasa`，`overlay.py` 已内置候选路径并支持 `fc-match :lang=zh` 自动回退。

### 掌机侧历史事实（后续若恢复部署供参考）
- TrimUI Brick Pro（Allwinner A133P + PowerVR GE8300，1024×768 `/dev/fb0`，Tina Linux 4.9）：PowerVR Vulkan 驱动调用任何 host readback 会 SIGSEGV，因此掌机侧只走 Route B（本机 GPU + WebRTC 推流）或 Route A（CPU 渲染）。
- 手柄 `js0`：右摇杆在本机是 `ABS_Z/RZ`（2/5）且扳机静止在 `-32767`，摇杆满推是 `32760`，不能把 `>31000` 归零。
- 系统 `MainUI` 抢 `/dev/fb0` 闪屏问题已在 `tools/run-webrtc.sh` 和 `brick-client` 通过 `SIGSTOP`/`SIGCONT` + `/tmp/stay_awake` 解决。
- 校园 Wi-Fi 有客户端隔离，掌机联调优先用 USB ADB（`adb forward`）或手机热点。

---

## 7. 测试与验证命令

```bash
# 1. 完整 59 项单元 + GPU 回归测试（约 2.2 秒）
PYTHONPATH=. .venv/bin/python -m unittest \
  tests.test_scene tests.test_handheld tests.test_coast_species \
  tests.test_advanced tests.test_desktop

# 2. 桌面真实 GLFW 窗口 20 帧冒烟测试（验证创建窗口、渲染、Blit、干净退出）
./run_desktop.sh --smoke-frames 20
```

---

## 8. 下一步待办

- [ ] **由用户实测 `./run_desktop.sh` 体验画面与手感**，按反馈继续精调参数（如海浪波幅/清澈度、沙滩风纹与湿沙反光强度、太阳色彩、模型细节等）。
- [ ] **Git 提交与推送**：用户确认当前桌面高精版满意后，将未提交的 M1–M4 文件 commit 并按指示 push 到指定分支（当前尚未 commit/push）。
- [ ] **（可选）更新本机 Intel Vulkan ICD**：运行 `bash tools/setup-vulkan-icd.sh` 或安装 `vulkan-intel`，桌面端即可无感切回 60+ fps 零拷贝 Vulkan。
- [ ] **课程最终提交物准备**（见 `docs/assign_requirement.md` 第 4 节）：
  1. 开源 GitHub 仓库整理 + 完整可执行说明；
  2. 系统设计说明文档（可直接基于本交接文档与 M1–M4 架构整理成报告）；
  3. 录制 5 分钟答辩演示视频（配合 `F1–F10` 逐项展示水体物理光学、动态湿沙、CSM/SSAO、Loop 细分线框、NURBS 编辑、8 页菜单与 *How to Fish* 玩法）；
  4. 整理与 AI 协同开发的交互记录。

---

## 9. 团队规则与协作习惯

- **未经用户明确要求，绝不自行执行 `git push`**；改动在本地验证通过后再等待用户确认。
- **沟通风格**：讲解技术方案时先给目录大纲并定义核心变量，避免碎片化叙述；不使用 LaTeX 公式（统一用纯文本、表格与代码块）；不扯无关的网络安全话题。
- **严禁使用现成游戏引擎/商业场景引擎**：保持纯自研“造轮子”路线（Python + NumPy + wgpu/WGSL），答辩时每一层算法都可对照源码讲清原理。
- **保护设备原有备份**：后续若操作掌机，不覆盖 `/opt/stellar/stellar/handheld.py.before-*` 与用户数据。
