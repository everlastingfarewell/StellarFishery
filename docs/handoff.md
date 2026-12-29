# StellarFishery 交接文档

更新于 2026-12-27。面向接手本仓库的队友或下一个 AI 会话。

---

## 0. 一句话现状

- **当前开发重心为 PC 桌面端高精计算机图形学版本（`./run_desktop.sh`）**，掌机 WebRTC 串流版（Route B）与纯 CPU 手持版（Route A）代码均完整保留且回归全绿。
- 桌面高精版已完成 **M1–M4 全管线落地 + 多轮写实画质与性能深度迭代**：
  - **M1 物理光学水面与水下生态**：3 级联 64×64 方向 JONSWAP GPU IFFT + 128×128 2D 阻尼波动方程接触场 + 8 级无缝 GPU Clipmap（0.125m 近景到 512m 地平线）+ 真实屏幕空间折射（防前景漏光）+ Beer-Lambert 吸收 + 24 步自适应 SSR 反射 + 波峰 SSS + 非对称拍岸涌浪（快速涌上宽缓浅滩、缓慢回退留下镜面湿沙）+ 4 尺度微气泡岸线泡沫 + 水下 Snell 窗口/TIR + **C∞ 平滑高斯细胞焦散与能量守恒明暗交织水底光斑** + 独立 Alpha 混合透明微气泡渲染管线（`pipe_bubble_fx`）。
  - **M2 层次热带沙滩与水蚀交织海底**：有机弯弧海湾岸线（`tropical_shore_x`）+ 宽阔 5 级分层海岸（水下水蚀交织沙浪 → 镜面暗色拍岸湿沙 → 潮湿中潮带+贝壳碎屑线 → 温暖粉质松软干沙+风蚀沙纹+枕状浅凹+实时脚印 → 沙丘草地与内陆热带椰林）+ 512×512 同步 2D 地形高度图 + 干沙粉质 Oren-Nayar 柔和漫反射与石英闪点。
  - **M3 全局精度与性能优化**：Reversed-Z `depth32float` + 4× MSAA MRT（`rgba16float` HDR + 法线/线性深度 G-Buffer）+ 双级 1024² 级联软阴影 CSM（5-tap 旋转 Poisson PCF）+ 半分辨率 SSAO 与 3×3 深度双边模糊（含天空背景细树冠防暗边）+ Karis 加权柔光 Bloom + ACES Filmic 色调映射 + **纯 NumPy 自研 Loop 细分曲面引擎（支持二面角折痕保留与 `F3` 实时 0/1/2 级切换）** + **静态世界 GPU 分块合批（Draw Call ~469 → ~65）与双缓冲流水线回读（`render_rgba_pipelined`）**。
  - **M4 写实热带资产与完整交互**：
    - **100% 热带植物与真 3D 实体立体叶片（零 `discard`，原生硬件 4× MSAA 丝滑边缘）**：54 环无缝阶梯叶痕椰子树（每株约 520 根真 3D 弧形 V 折小叶）、3 级 Weber-Penn 热带榕树（成簇立体卵叶+气生根）、真 3D 风裂平行波纹芭蕉丛与立体海岸剑蕨，彻底消除透叶天空锯齿颗粒与屏闪。
    - **高精雕塑地貌与水下生物**：1280 面/瓣（L2 达 5120 面/瓣）向量化折痕玄武岩礁石（3D Triplanar 多尺度碎石法线）、4 种高精度珊瑚礁（3 级鹿角珊瑚/迷宫脑珊瑚/60 段褶皱桌状珊瑚/中空沟槽管海绵）、5 种解剖级热带鱼与蝠鲼/海月水母（含 GPU 实时摆尾/振翅/伞状脉动动画）。
    - **工艺木材与完整玩法**：33.8m 加长渡口、渔夫小屋、烤炉/工作台/弹药箱/交易板（木板山纹年轮+木节+倒角拼缝+竖柱顺纹+独立麻绳材质+水线湿木反光）；全 3D 滑动碰撞（树干/木屋护栏/加长栈桥上下表面/礁石顶部）；真实重力跳跃 + 水中 3D 随视角朝向游泳；人物中心滚轮无级变焦（第三人称 8.5m..1.5m ↔ 第一人称 60°..28° FOV）；简洁 HUD + `Esc` GPU 毛玻璃模糊帮助弹窗。
- **当前分支**：`feat/webrtc-gpu-fishery`（已同步推送至 `origin/feat/webrtc-gpu-fishery`）。
- **验证状态**：**59/59 项单元与 GPU 回归测试全过**（含水下脑珊瑚零 NaN 黑斑与双缓冲流水线回读防回归测试）；本机 Arch Wayland（Intel Iris Xe + Mesa OpenGL 4.6 Core）下 `./run_desktop.sh --smoke-frames 20` 实机窗口 20 帧渲染与退出正常（退出码 0），1280×720 4× MSAA 全特效实测 **30–42 fps**。

---

## 1. 分支、提交与工作区状态

| 分支 | 说明 |
| --- | --- |
| `feat/webrtc-gpu-fishery` | **当前主工作分支**（与 `origin/feat/webrtc-gpu-fishery` 同步） |
| `feat/brick-menu` | 早期掌机菜单基线（`184aade`） |
| `origin/codex/camera-motion-performance` | 更早手持海岸基线（`44b0772`） |
| `main` | 较早的集成分支，不要直接基于它开发 |

近期提交演进（从新到旧）：

```text
HEAD    Fix underwater NaN artifacts, double FPS via batching/pipelining, upgrade 3D foliage/rocks/wood/soft sand & dappled seabed caustics
09acf8b Add high-precision desktop ocean renderer, tropical coastal assets, 3D collision & character camera zoom
184aade Fix 360-degree swimming turn, character heading follow, and right-stick threshold
f687a4b Add articulated 3D fisherman/diver, smooth camera, auto-swim fish fleeing, dual-stick fishing QTE, forest and coral reefs
a570f25 Pause MainUI with SIGSTOP and hold /tmp/stay_awake for flicker-free /dev/fb0
89f3371 Add Route B GPU Vulkan renderer, WebRTC Brick Pro streaming, NURBS, 3D collision and How to Fish gameplay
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
- 当前本机 `/usr/share/vulkan/icd.d/` 未安装 `vulkan-intel`，因此 `wgpu` 自动运行在 Mesa Intel Iris Xe OpenGL 4.6 Core + 双缓冲异步回读 GLFW Blit 上（完全正常，30–42 fps）。
- 如需恢复零拷贝 Vulkan 呈现以进一步提速，安装 `vulkan-intel`（或运行 `bash tools/setup-vulkan-icd.sh`）后无需改代码，`./run_desktop.sh` 会自动切换。

### 2.2 原始独立海洋物理演示（保留兼容）

```bash
./run.sh          # 运行 examples/demo.py（需要 Vulkan 驱动可用）
```

### 2.3 掌机版（暂缓，保留待最终答辩联动）

- **Route B（本机 GPU 渲染 + Go `pion/webrtc` 推流至 TrimUI Brick Pro）**：`tools/run-webrtc.sh`（驱动 `stellar/stream_host.py` + `stellar/gpu_renderer.py` + `tools/webrtc/cmd/{host-relay,brick-client}`），已通过 `SIGSTOP`/`SIGCONT` 暂停 `MainUI` 解决 `/dev/fb0` 闪屏。
- **Route A（纯掌机 CPU 独立运行）**：`adb shell /mnt/UDISK/Apps/StellarFishery/launch.sh`（`stellar/handheld.py`，约 6 fps）。

---

## 3. 桌面高精渲染管线与课程评分映射

### 3.1 每帧 6-Pass 渲染流与核心算法

| Pass | 文件与入口 | 输入 / 输出 | 核心图形学算法 |
| --- | --- | --- | --- |
| **Pass 0** | `desktop_ocean_sim.wgsl` (`fft_rows`, `fft_cols`, `wave_step`, `foam_step`) | `fft_seed (3×64²)`、`bath_field (512²)`、`contacts` → `ocean_field`、`wave_state (128²)`、`foam_state (128²)` | 3 级联 64×64 JONSWAP 分离式 IFFT（256m/32m/4m + 320m 涌浪）；128×128 滚动 2D 阻尼波动方程（游动尾流/浮标/射水）；雅可比白帽 + 岸线拍浪 + 持久湿沙与沙滩实时脚印 |
| **Pass 1** | `desktop_world.wgsl` (`csm_near_vs`, `csm_far_vs`, `csm_alpha_fs`) | 静态合批网格 + 动态物体 → `csm_near_tex` (1024², 18m)、`csm_far_tex` (1024², 90m) | 纹素对齐防抖动双级联阴影贴图；因全部树叶已升级为真 3D 实体几何，零 `discard`、保留硬件 Early-Z |
| **Pass 2** | `desktop_world.wgsl` (`sky_vs/fs`, `opaque_vs/fs`) | CSM + `ocean_field` + `foam_state` → 4× MSAA `hdr_msaa` / `opaque_color` + `opaque_gbuf` + Reversed-Z `depth32float` | 物理 Rayleigh/Mie 大气与云层；M2 粉质干沙（Oren-Nayar 柔光 + 暖凹坑反弹 + 风蚀沙纹 + 石英闪点）+ 动态暗色镜面湿沙 + 水下水蚀 Y 型交织沙浪；C∞ 平滑高斯细胞水底焦散与明暗光斑调制；3D Triplanar 礁石、工艺木纹、粗糙热带树皮、3D 实体叶片 SSS、珊瑚钙化孔隙与鱼类鳞片 PBR |
| **Pass 3** | `desktop_post.wgsl` (`ssao_fs`, `ssao_blur_fs`, `ssao_apply_fs`) | `opaque_gbuf` → 半分辨率 `ssao_blur` → 乘算叠加至 `opaque_color` 与 `hdr_msaa` | 16 核世界空间半球 SSAO（含退化法线 NaN 防护与天空背景细树冠防暗边放松）+ 3×3 深度双边模糊 |
| **Pass 4a/4b** | `desktop_water.wgsl` (`water_vs/fs`) + `pipe_bubble_fx` (`bubble_fs`) + `pipe_viewmodel` | 8 级 Clipmap + 海洋模拟缓冲 + `opaque_color/gbuf` → `scene_hdr (rgba16float)` | 浅化衰减 + 远距粗糙度抗闪烁 + 4 层微细法线 + 防漏光折射 + Beer-Lambert 吸收 + 24 步 SSR + 波峰 SSS + Snell 窗口/TIR + 4 尺度微气泡岸线泡沫（开阔无泡区提前跳过 Voronoi）；紧接 Alpha 混合透明微气泡/海雾管线；4b 独立清深度绘手持武器/钓竿 |
| **Pass 5** | `desktop_post.wgsl` (`post_fs`) | `scene_hdr` + `hud_tex (rgba8unorm)` → 窗口输出 / 双缓冲回读纹理 | NaN 净化 + Karis 加权紧致 8 核柔光 Bloom + `Esc` 24-tap 高斯毛玻璃背景虚化 + 水下暗角 + ACES Filmic 色调映射 + Gamma 2.2 + 缓存 HUD/菜单合成 |

### 3.2 与 `docs/assign_requirement.md` 40 分标准对照

- **基本要求 35 分（7 项全齐，按 `M` 打开 8 页菜单逐页演示）**：
  1. 建模：6 种基本体（立方体/球/圆柱/圆锥/可调边数多面棱柱与棱台）+ 交互放置。
  2. 存储：OBJ + MTL 文件浏览导入与自定义命名导出。
  3. 编辑：PBR 颜色/金属度/粗糙度/4 种程序纹理及密度实时编辑。
  4. 变换：XYZ 平移、XYZ 旋转、均匀/分轴缩放、重置变换。
  5. 光照：方向太阳光预设 + 点光源 XYZ 位置/颜色/光强/环境光/实时阴影开关。
  6. 漫游：Zoom In/Out、Pan、真 Orbit 环绕、Zoom To Fit（选中/全场景）、重置视角。
  7. 记录：多帧录制/回放/WebP 导出 + 无菜单高清 PNG 截图（`F8` 或菜单）。
- **高级要求加分项（满分 5 分，超额覆盖 6 项纯自研“造轮子”能力）**：
  1. **NURBS 曲面建模**（[nurbs.py](file:///home/520zyp/programs_mine/graph_project/StellarFishery/stellar/nurbs.py)，Cox-de Boor 递推，4 预设 + 控制点高度/权重实时编辑）+ **自研 Loop 细分曲面**（[subdiv.py](file:///home/520zyp/programs_mine/graph_project/StellarFishery/stellar/subdiv.py)，`F3` + `F9` 现场对比）。
  2. **实时 3D 碰撞检测**（[game.py](file:///home/520zyp/programs_mine/graph_project/StellarFishery/stellar/game.py)，树干/木屋护栏/33.8m 栈桥顶底面/礁石顶面滑动 3D 碰撞，菜单可开关）。
  3. **高级光照与水面光学**：2 级 CSM 软阴影 + 物理 GPU-FFT 涌浪驱动的 C∞ 平滑色散 **Caustic（焦散）** 与明暗光斑 + 位移海洋 + **SSAO** + SSR 反射/屏幕空间折射 + ACES HDR（`F4`/`F5`/`F6` 均可现场开关对比）。
  4. **完整 3D 游戏玩法**：*How to Fish* 循环（抛竿 → 咬钩 → 平衡拉力条 QTE → 大鱼跃空射击双倍金币 → 烤炉烹饪 → 出售料理/解锁武器 + 3D 随视角潜水游泳惊鱼）。
  5. **精细建筑与生态资产**：33.8m 热带栈桥（带护栏麻绳、灯笼、潮湿木桩）、渔夫小屋（可开关铰链门、反光窗格、山纹墙板）、营地烤炉/工作台/弹药箱/交易板、3D 实体热带椰林/芭蕉/榕树、4 类雕塑珊瑚与 5 类解剖级鱼群。
  6. **复杂材质效果**：粉质干沙与镜面拍岸湿沙、水蚀交织海底沙浪、3D Triplanar 玄武岩礁石、山纹年轮与木节工艺木、粗糙环形叶痕椰树皮、实体叶脉 SSS 与透明薄膜水下微气泡。

---

## 4. 桌面键鼠操作与答辩热键

沿岸 720 米划分为 20 个宽 36 米的区块。每个区块从沙滩延伸至深海，包含相同的鱼群配置和独立的运动时钟。玩家所在区块逐帧更新，两侧相邻区块每 0.2 秒更新一次，运动速度降至 35%。其他区块冻结，重新进入时从原来的位置继续游动。

桌面版从 09:00 开始，现实 24 分钟对应游戏一天。日光在 06:00 至 18:00 从海侧（东）移动至陆侧（西），夜间由较弱的月光沿同向移动。光色按时刻插值 HSL，再转为线性 RGB。潮汐独立于日照，按[平均半日潮](https://oceanservice.noaa.gov/education/tutorial_tides/tides05_lunarday.html)折算，两次高潮间隔 745 秒，潮位振幅 0.28 米。近岸短浪叠加在潮位上。

玩家涉水、游泳、鱼群近水面游动和跃鱼落水都会扰动局部波面。潮间带生物部分露出水面时，涌浪会在它们周围留下泡沫。水面上方加强了反射和水下光衰减，水下仰视保留折射窗口。

- **移动与游泳**：`WASD` 移动（`Shift` 加速）；陆地 `Space` 真实物理重力跳跃；涉水进入海湾后自动切换**3D 随视角游泳**（视角朝下按 `W` 下潜、朝上按 `W` 上浮，水面自动封顶不飞天，已移除 `Ctrl` 下潜）。
- **视角与变焦**：**鼠标右键拖动**（或方向键）转视角；**滚轮**围绕人物位置平滑缩放视距与光学焦距（第三人称 `8.5m..1.5m` ↔ 第一人称 `60°..28° FOV`，角色脚步不位移）；`V / Tab` 切换第一/三人称。
- **钓鱼与互动**：`Ctrl+1–4` 切换工具（海钓竿 / 鱼叉枪 / 霰弹枪 / 电击发射器）；**左键**抛竿或射击；进入**钓鱼 QTE** 后按住左键或 `S` 拉杆增拉力、`W` 送杆降拉力，不操作时自然松弛不会误断线；**中键 / `K`** 投放水面冲击波纹；`F` 与营地设施互动。
- **菜单与帮助**：
  - `Esc`：漫游时打开或关闭**操作说明**（收纳全部键鼠与 `2–9`、`0` 热键说明，默认视野保持干净）。
  - `M` 或 `Enter`：开关 8 页课程基础功能菜单（方向键导航、`Enter` 确认、`Esc / Backspace` 返回关闭）。
- **答辩演示热键（`2–9`、`0`）**：
  - `2` 64×64 FFT 海况频谱（平镜浅湾 / 热带微风 / 涌浪海湾 / 风浪大作）
  - `3` **Loop 细分曲面等级（L0 → L1 → L2）**
  - `4` 开关 **SSAO** · `5` 开关 **双级联 CSM 软阴影** · `6` 轮换水面光学对比（全开 / 关 SSR / 关焦散 / 关泡沫）
  - `7` 一键传送（栈桥 ↔ 营地 ↔ 水下珊瑚礁） · `8` 高清截图至 `shots/desktop-NNN.png`
  - `9` **通用线框模式**（展示 Clipmap、自适应海岸与 Loop 细分拓扑） · `0` 开关左上角帧率、游戏时间与海况，默认关闭

---

## 5. 代码结构总览

```text
run_desktop.sh                桌面高精版启动脚本
run.sh                        早期独立海洋 demo 启动脚本
shaders/
  desktop_ocean_sim.wgsl      [M1] 64x64 3级联 FFT + 2D Wave PDE + 雅可比泡沫/湿沙/脚印计算着色器
  desktop_world.wgsl          [M1-M4] CSM + 天空 + 粉质干沙/水蚀海底沙浪 + C∞ 焦散光斑 + Triplanar 礁石/木纹/树皮/3D叶片/珊瑚/鱼/透明微气泡
  desktop_sky.wgsl            日月、云层与水面倒影共用的天空着色函数
  desktop_water.wgsl          [M1] 8级 Clipmap + 微细法线 + 折射/Beer-Lambert + SSR + SSS + Snell + 4尺度泡沫
  desktop_post.wgsl           [M3] 半分辨率 SSAO + 3x3 双边模糊 + Karis Bloom + 毛玻璃虚化 + ACES + HUD 合成
  world3d.wgsl                Route B 掌机串流版 3D 着色器
  fft.wgsl / ocean.wgsl / surface.wgsl / foam.wgsl / opaque.wgsl / wave.comp   原始海洋引擎着色器
stellar/
  desktop_app.py              桌面主程序（GLFW-GL / WGPU 双呈现 + 3D游泳/变焦 + Esc 帮助 + Hyprland 失焦恢复 + 热键）
  desktop_renderer.py         桌面 6-Pass 高精渲染器（静态分块合批 + 双缓冲流水线回读 + 透明气泡管线 + 海岸地形）
  subdiv.py                   纯 NumPy Loop 细分曲面引擎（带折痕边保护）
  assets_hq.py                M4 高精实体 3D 椰树/芭蕉/榕树/剑蕨 + 1280面折痕礁石 + 4种珊瑚 + 5种解剖级鱼群 + 建筑/武器/钓竿
  app.py                      核心 App 状态机、8 页菜单、录制器、OBJ/NURBS/变换逻辑
  game.py                     How to Fish 玩法、平衡钓鱼 QTE、离岸鱼群、营地与全 3D 碰撞检测
  character.py                15 部件关节渔夫/潜水员动画、人物中心变焦与平滑第一/三人称相机
  nurbs.py                    纯 NumPy Cox-de Boor NURBS 曲面建模与实时编辑
  scene.py / objio.py / raster.py   基础网格体素、OBJ/MTL I/O、CPU 光栅器
  overlay.py / menu.py / keyboard.py   精简 HUD / Esc 帮助 / 8页菜单 / QTE 绘制（Arch 中文字体适配）
  gpu_renderer.py / stream_host.py     Route B 掌机串流渲染与宿主
  handheld.py / coast.py / input.py    Route A 掌机 CPU 运行入口与手柄驱动
  mesh.py / waves.py / spectrum.py / simulation.py / renderer.py / config.py / platform.py  底层海洋模块
tests/
  test_desktop.py             桌面细分、M4 资产、3D 碰撞、3D 游泳、变焦、NaN 零黑斑与双缓冲流水线测试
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
1. **水下九点星形黑斑（MSAA → SSAO → Bloom 的 NaN 传染）**：高密脑珊瑚沟壑内相反法线落入同一像素的 4× MSAA 后 Resolve 为 `(0,0,0)`，`ssao_fs` 做 `normalize()` 产生 `NaN`，再被 8 核 Bloom 扩散成 9 点星形黑斑。已在全部着色器加 `safe_normalize3` / `sanitize_rgb`、`ssao_fs` 过滤退化法线，并在 `test_desktop.py` 锁定零黑斑防回归。
2. **多核 CPU 占 8% 却只有 ~19 fps 的根因**：12 核/16 线程 Raptor Lake 上 Python 单线程跑满 1 核仅显示 ~8% 总 CPU；此前未合批每帧提交 ~469 物体 × 3 Pass 外加同步 `map_sync` 硬等。改为**静态分块 GPU 合批**（~469 → ~65 Draw Call）+ **双缓冲流水线回读** + 着色器提前剔除后，帧率提升约 2 倍（30–42 fps）。
3. **透叶天空锯齿颗粒与远景树叶花屏屏闪**：4× MSAA 无法抗锯齿片元 `discard` 镂空，导致交叉细缝呈 1× 锯齿并触发半分辨率 SSAO 暗边与 Bloom 闪烁。已将全部棕榈/芭蕉/榕树/剑蕨改造成**真 3D 实体立体叶片（零 `discard`）**，并加入 SSAO 天空轮廓放松与 Karis 柔光 Bloom，彻底恢复原生 4× MSAA 丝滑边缘与硬件 Early-Z。
4. **圆柱树干竖向 UV 接缝拉链条纹**：闭合柱面若首尾共用 `si=0` 顶点，最后一个面片 UV 从 `0.95` 跳回 `0.0` 会压缩整张纹理成竖条。已在椰树干采用 `segs + 1` 列复制接缝顶点（`uv.x = 0.0..1.0`）并平均接缝法线。
5. **水底焦散粗糙方格条纹**：对 64×64 双线性 FFT 网格直接做有限差分会产生分段常数的 6.25cm 网格硬线。已改用实时 FFT 涌浪位移平滑驱动的 **C∞ 高斯 Voronoi 细胞光网 + 大尺度明暗光斑**，彻底消除网格感。
6. **Wayland / Hyprland 兼容**：OpenGL 下避开 `rendercanvas` 的 `wgpuSurfaceConfigure` panic，自动走原生 GLFW OpenGL 3.3 Core Blit；切窗失焦时自动触发 `clear_inputs()` 并持续泵出 GLFW 事件，彻底解决 Hyprland 切前台无响应。
7. **OpenGL downlevel 与细分水密约束**：计算着色器统一用 `storage buffer` 禁用 `rg32float` 存储纹理；线框模式走显式 `PipelineLayout` + 通用 `line-list` 边索引；礁石经闭合二十面体细分与向量化折痕法线拆分，杜绝裂隙；128×128 环形缓冲大位移整表清零防止暗条纹；`overlay.py` 适配 Arch 本机中文字体（`MapleMono-NF-CN` / `Sarasa` / `fc-match`）。

### 掌机侧历史事实（后续若恢复部署供参考）
- TrimUI Brick Pro（Allwinner A133P + PowerVR GE8300，1024×768 `/dev/fb0`，Tina Linux 4.9）：PowerVR Vulkan 驱动任何 host readback 会 SIGSEGV，掌机侧只走 Route B 或 Route A。
- 手柄 `js0`：右摇杆为 `ABS_Z/RZ`（2/5），扳机静止在 `-32767`，摇杆满推 `32760`，不可把 `>31000` 归零。
- `MainUI` 抢 `/dev/fb0` 闪屏问题已在 `tools/run-webrtc.sh` 和 `brick-client` 通过 `SIGSTOP`/`SIGCONT` + `/tmp/stay_awake` 解决；校园 Wi-Fi 有客户端隔离，优先 USB ADB（`adb forward`）。

---

## 7. 测试与验证命令

```bash
# 1. 完整 59 项单元 + GPU 回归测试（含零 NaN 黑斑、3D 碰撞/游泳/变焦、双缓冲回读）
PYTHONPATH=. .venv/bin/python -m unittest \
  tests.test_scene tests.test_handheld tests.test_coast_species \
  tests.test_advanced tests.test_desktop

# 2. 桌面真实 GLFW 窗口 20 帧冒烟测试（验证创建窗口、渲染、双缓冲 Blit、干净退出）
./run_desktop.sh --smoke-frames 20
```

---

## 8. 下一步待办

- [ ] **（可选）安装本机 `vulkan-intel`**：运行 `sudo pacman -S vulkan-intel` 或 `bash tools/setup-vulkan-icd.sh`，桌面端可自动无感切回 60+ fps 零拷贝 Vulkan 呈现。
- [ ] **课程最终提交物准备**（见 [assign_requirement.md](file:///home/520zyp/programs_mine/graph_project/StellarFishery/docs/assign_requirement.md) 第 4 节）：
  1. 开源 GitHub 仓库整理 + `README` 启动与交互说明；
  2. 系统设计说明文档（可直接基于本交接文档第 3、6 节整理成正式报告）；
  3. 录制 5 分钟答辩演示视频（配合 `2–9`、`0` 与 `Esc` 展示光学水面、动态湿沙、粉质干沙、3D 热带植被、水下斑驳光影与交织沙浪、Loop 细分线框、NURBS 编辑、8 页菜单与 *How to Fish* 完整玩法）；
  4. 整理与 AI 协同开发的交互记录。

---

## 9. 团队规则与协作习惯

- **未经用户明确要求，绝不自行执行 `git push`**；改动在本地验证通过后再等待用户确认。
- **沟通风格**：讲解技术方案时先给目录大纲并定义核心变量；不使用 LaTeX 公式（统一用纯文本、表格与代码块）；不扯无关的网络安全话题。
- **严禁使用现成游戏引擎/商业场景引擎**：保持纯自研“造轮子”路线（Python + NumPy + wgpu/WGSL），答辩时每一层算法都可对照源码讲清原理。
- **保护设备原有备份**：后续若操作掌机，不覆盖 `/opt/stellar/stellar/handheld.py.before-*` 与用户数据。
