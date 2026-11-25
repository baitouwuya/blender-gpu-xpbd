# GPU XPBD Cloth — Blender 5.3+ 统一多物理场 GPU XPBD 引擎扩展 (v1.0 Architecture / v0.2.6+ Compat)

专为 **Blender 5.3+** 打造的原生物理加速扩展（Extension），现已在 `feat/unified-xpbd-v1` 完成 **Unified XPBD Multi-Physics Engine (v1.0)** 架构重构：
- **单库单世界（`libgpu_xpbd_world` / C ABI v10000）**：统一动态 `2×` 扩容 `ParticlePool`、`RigidBodyPool`、共享 `DynamicSAHBVH`（动/静态障碍物）、共享 5 种 GPU 空间力场、多层级空间哈希与线性 3D 计数排序网格，彻底突破原有 30 万液体粒子 / 16 刚体硬上限。
- **薄 Compute RHI + Slang 单源着色器（63 个统一内核 + M5 热核覆盖）**：构建期通过 `tools/fetch_slang.py` 与 `tools/compile_shaders.py` 由单一 `.slang` 源自动生成内嵌 **MSL 3.0**（Apple Silicon 运行时统一 `MTLLibrary` + 验证隔离 `MTLBinaryArchive`）、**SPIR-V 1.3**（Vulkan 1.1+，零 float32 原子扩展依赖，AMD / Intel / MoltenVK 全面支持液体与耦合）与 **CUDA C++**，终端用户扩展包保持**零外部 SDK 依赖**。
- **同子步多物理场双向耦合（`CouplingModule`）**：
  - **液体 ↔ 布料 / 毛发**：重心投影动量守恒 + 双向阻力/浮力 + 物理浸湿 `xpbd_wetness` 逐顶点质量增重调制与零拷贝渲染属性输出；
  - **布料 / 毛发 ↔ 6-DOF 动态刚体**：共享 6×6 Schur 补 Cholesky 求解与刚体附着约束（如风帆拉动浮船、布料吊床兜住重球）；
  - **液体原生升级**：补齐动态/形变 BVH 障碍物、5 种空间力场、Vulkan 1.1+ 液体后端与 Blender Geometry Nodes 实时时间轴播放（含 OpenVDB 实时液面）。
- **Apple Silicon / NVIDIA / Vulkan 三后端全覆盖**：
  - **NVIDIA 显卡（Windows / Linux 默认首选）**：动态加载 `nvcuda.dll` / `libcuda`、`CUgraphExec` 整帧提交与页锁定异步 DMA。
  - **Apple Silicon 芯片（macOS 默认首选）**：原生 `Metal.framework`、UMA `MTLResourceStorageModeShared` 零拷贝、Tracked Serial 单 Encoder 与 M5 热核特化（Cloth/Hair `0.81×–1.05×`、Fluid `0.68×–1.02×` 对标 v0.2.6 原生极限版）。
  - **AMD / Intel / 跨厂商显卡**：动态加载 `vulkan-1.dll` / `libvulkan` / `MoltenVK` 运行内嵌 SPIR-V 1.3 计算管线。
- **零外部 Python / SDK 运行时依赖**（同时保留 v0.2.6 兼容二进制与面板路径）。

---

## 核心技术特性（借鉴工业界成熟 GPU 衣物方案）

1. **Small-Steps XPBD + Welsh-Powell 图着色 Gauss-Seidel + 真实面外二面角弯曲**
   - 借鉴 *Macklin et al. 2019 (Small Steps in Physics Simulation)*、*Fratarcangeli et al. 2016 (Vivace)* 与 *Bridson et al. 2003* 二面角铰链公式。
   - 初始化阶段采用按度数排序的 **Welsh-Powell 贪心图着色**拆分边拉伸（2-vertex Stretch + 单边只抗拉双内对角线，彻底消除四边面 $K_4$ 刚性四面体锁死与斜向折叠“拧麻花”）与 **`/` vs `\` 剖分无关对称 4 顶点面外二面角弯曲铰链（Dihedral Angle Bending）**，彻底解耦弯曲刚度与面内拉伸柔度，在 $S^1$ 分支切口处连续平滑过渡。
2. **服装专用拓扑处理（C++ 逐件独立 UV 接缝焊接 + 松散边版片缝合 + 弹性感知测地线 LRA）**
   - **Native Per-Garment Split-UV Seam Welding**：在 C++ 层按 `garment_id` 隔离自动焊接空间重合的 UV 裂口顶点用于物理求解，解算完成后散射回原始渲染网格，既防止紧贴合模拟的多件衣物跨件误焊，又 100% 保留原始 UV 与材质法线。
   - **Pattern Sewing Springs**：兼容 Blender 原生服装版片工作流，自动识别无面松散边（`is_loose == True`）并在预滚（Pre-Roll）与模拟中平滑拉合缝制。
   - **Elasticity-Aware Geodesic LRA Tethers**：按服装隔离运行多源 Dijkstra 预计算曲面测地距离，并随 `stretch_compliance` 自动放宽弹性伸长裕度，兼顾高弹针织与防超弹性拉扯。
   - **逐件独立物理配置（`GpuXpbdGarmentConfig`）与逐顶点物理权重贴图组**：每件参与耦合联算的衣物在 GPU 上拥有独立的摩擦、阻尼、约束瑞利阻尼、风场、气压/体积约束、自碰撞、收缩率与刚度结构体，并支持拉伸刚度、弯曲刚度、碰撞厚度、摩擦系数、**局部抽褶收缩（Shrink）**与**面质量密度（Mass）**共 6 组顶点权重贴图/几何节点场（Field）；按规范顺序排序，保证从任意一件衣物发起烘焙结果 **100% 逐位一致（Order-Invariant）**；同时对不存在或拼写错误的顶点组提供 UI 实时标红告警与烘焙安全回退（反转开关不会把缺失组误当成全 `1` 权重冻结整件衣服）。
   - **XPBD 气压充气与封闭网格精确体积守恒 + 约束空间瑞利阻尼 + Blender 空间力场**：
     - **Pressure & Closed-Volume Preservation**：同时支持开口船帆/斗篷/降落伞的三角面法向气压鼓胀（Pa），以及封闭羽绒服/抱枕/气球的尺度无关全局 XPBD 精确体积守恒与充气约束（$C_{\text{vol}}(\mathbf{x}) = V(\mathbf{x}) - \kappa V_0$）。
     - **Constraint-Space Rayleigh Damping（Macklin et al. 2016 Eq. 19）**：仅衰减布料内部拉伸与二面角折痕高频弹性震荡，完全不产生刚体自由落体空气拖滞。
     - **GPU 原生空间力场（Spatial Force Fields）**：直接在 GPU 上并行评估 Blender 原生 `Wind`（含距离衰减与湍流噪波）、`Force`（点吸/斥力）、`Vortex`（漩涡）、`Turbulence`（三维平滑连续噪波湍流）与 `Harmonic`（谐振目标牵引）效应器。
3. **高鲁棒性 SAH 碰撞体 BVH、尺度无关接触检测与多件套双向耦合联算**
   - **3 轴 8-Bin SAH BVH + 角度加权伪法线（Baerentzen & Aanaes 2005）**：采用表面积启发式（SAH）构建紧凑碰撞体 BVH，内部节点采用 `volatile` 跨 SM L2 一致性自底向上重拟合；所有焊接容差、遮挡射线与静息间隙阈值均按服装平均边长自适应缩放（支持 `0.1x` 微缩模型至 `10x` 巨型场景）。
   - **多层级 AABB 空间哈希同件/跨件 `V-T` + `E-T` 碰撞与多固体口袋内衬保护**：采用二进多层级 AABB 空间哈希（支持 `100:1` 极端跨尺度网格而无漏检或单 Warp 串行退化）、连通片一致多固体口袋内衬宿主掩码（深穿插外布沿法线平滑解穿，而真实口袋内衬保留在所属闭合碰撞体内）、同件与跨件双向点面（`V-T`）+ 边面（`E-T`）自碰撞及仅张力（Tension-Only）后碰撞拉伸抛光；视口点击烘焙采用非阻塞模态计时器驱动（支持 `ESC` 或面板按钮随时取消并保留已烘焙帧），命令行/脚本调用自动走同步无阻塞路径；`Live Drape` 与 `Bake` 共享统一的 `SimulationSession` 会话引擎（完整支持多件套联算与骨骼实时交互）。
4. **烘焙后稳定性自检（Post-Bake Stability Self-Check）**
   - 流式 `O(V + E)` 监控整个烘焙区间的**最大边长拉伸比（Max Edge Stretch Ratio）**与**持续高频振荡抖动顶点数（Jittering Vertices）**，超阈值时主动弹出 `WARNING` 横幅并在侧边栏标红提示，避免渲染完才发现炸布或局部抖动。
5. **单次整帧命令提交（CUDA `CUgraphExec` + Vulkan 可复用 `VkCommandBuffer`）与零分配热路径**
   - CUDA 路径自动将整帧所有子步捕获为单个 `CUgraphExec` 实例配合 `cuMemAllocHost` 页锁定异步 DMA；Vulkan 路径采用双 Arena 显存池化与常驻映射 Staging 缓冲区录制单次提交 `VkCommandBuffer`，配合 Python 侧 `memoryview` 零拷贝落盘与 `StructRNA` / `load_pre` 全生命周期守护。
6. **非破坏性 Blender 5.3 工作流与视口实时交互加速**
   - **原版风格几何节点工作流（`GPU Cloth Dynamics` / `GPU Hair Dynamics` / `GPU Collider` / `GPU Pin Positions`）**：与原生 `Cloth Dynamics` / `Hair Curves` 操作一致，支持 `Spacebar` 时间轴自动 GPU 实时解算、无损增量迁移 `Schema v9/v10` 图结构、7 路逐顶点 Field 输入（`Pin Group` / `Stretchiness` / `Bendiness` / `Friction` / `Collision Radius` / `Mass` / `Shrink`）、**Groom 造型毛发三模引导解算优化**（支持程序化 Groom 修改器栈在 `Interpolate` / `Duplicate` 子发生成前直接解算雕刻引导线的 `Before Children` 模式、独立 `External Guide Curves` 外部引导曲线物体驱动，以及识别 `groom_guide` / `is_guide` / `guide_curve_index` / `groom_group_id` / `clump_id` 的零跨束泄漏长度匹配 `Guide-Proxy` 切线蒙皮与 Morton 序 GPU 引导自碰撞加速）、逐碰撞体独立 `Margin` 与 `Friction` 覆盖、完整开放的缝合/LRA/气压/约束阻尼高级接口、GPU 直接写出并按需读取逐顶点 `Residual Error`（拉伸比场），以及静止/刚体碰撞体免 `to_mesh()` / 免 BVH 重拟合极速路径。
   - **高速时间轴烘焙（Bake GPU Cache `.pc2`）**：流式写出二进制 `.pc2` 点缓存并自动挂载原生 C++ `MESH_CACHE` 修改器，智能插入在 `ARMATURE` 之后、`SOLIDIFY` / `SUBSURF` 之前。
   - **视口实时交互试穿与 3D 抓拽塑形（Live Drape + `Ctrl+LMB` Grab + 自适应帧率）**：基于 `GPU_Live_Drape` 形态键以 60Hz 驱动视口交互悬垂，支持按住 `Ctrl + 鼠标左键` 在 3D 视口直接射线拾取抓拽布料整理褶皱（滚轮实时调节笔刷半径，抓拽中仍遵守角色碰撞防穿模）、可选迟滞防抖**实时自适应帧率（Adaptive Realtime FPS）**，并可一键保存当前帧形态键（`To Shape Key`）。
   - 内置 6 组标定面料预设：**丝绸轻纱 (`SILK`)**、**日常棉质 (`COTTON`)**、**百褶裙/制服呢 (`PLEATED_UNIFORM`)**、**牛仔/厚外套 (`DENIM_COAT`)**、**弹力针织 (`KNIT_STRETCH`)**、**皮革/重披风 (`LEATHER`)**。

---

## RTX 4090 实测性能与稳定性基准（Blender 5.3.0 / Windows x64）

| 测试负载 | 网格与碰撞规模 | 求解配置 | 单帧 GPU 耗时 | 等效帧率 | 稳定性指标 |
| --- | --- | --- | ---: | ---: | --- |
| 标准布料基准 (`benchmark_gpu`) | 10,201 顶点 / 20,000 三角面 + 每子步自碰撞 + 地面 | `16 Substeps × 3 GS` | **3.47 ms** | **288 FPS** | 零穿透 |
| 真实角色 630 帧走秀 (`xianxia` 裙筒含自碰撞) | 3,072 顶点长裙 + 7,836 面角色（188 开口边/脚趾缝）+ 点面自碰撞 | `16 Substeps × 3 GS` | **5.53 ms** | **181 FPS** | 站立/结尾 **0 抖动点 (`0.42 mm`)**，`F515/F630` `1.03x`，`F475` `1.36x` |
| 仙侠交领广袖两件套 (`RobeTop` + `RobeSkirt` 630f) | 4,009 顶点广袖上衣 + 4,703 顶点交窬裙 + 360° 转身/高抬手/抬腿 | `16 Substeps × 3 GS` | **8.31 / 6.40 ms** | **120 / 156 FPS** | 全程 **0 露臂 (`0/550`)**、**0 露腿 (`0/872`)**、站立/结尾 **0 抖动点**，自穿插面降 `10x–35x` |
| 真实角色开口低模 + 静止长袍 | 2,928 顶点长袍 + 截断手腕开口粗糙身体（80 开口边） | `20 Substeps × 4 GS` | **5.08 ms** | **197 FPS** | `1.06x` 边长比 / `0` 抖动点 (`0.008 mm`) |
| 骨骼角色 60° 抬腿 + 90° 转身（含自碰撞） | 2,944 顶点半裙 + 蒙皮开口粗糙身体动画（48 帧） | `16 Substeps × 4 GS` | **4.91 ms** | **204 FPS** | `1.27x` 边长比 / `0` 抖动点 / 零穿腿翻面 |
| 高精度重型服装（CUDA 交互档） | 40,401 顶点 / 80,000 三角面 / 240,000 约束 + 4,096 面动态角色 BVH + 自碰撞 + 风场 | `8 Substeps × 2 GS` | **2.54 ms** | **393 FPS** | 实时视口交互 |
| 高精度重型服装（Vulkan 交互档） | 40,401 顶点 / 80,000 三角面 / 240,000 约束 + 空间哈希自碰撞 | `8 Substeps × 2 GS` | **3.41 ms** | **293 FPS** | 通用跨厂商 Compute |
| 高精度重型服装（CUDA 烘焙档） | 40,401 顶点 / 80,000 三角面 / 240,000 约束 + 4,096 面动态角色 BVH + 自碰撞 + 风场 | `16 Substeps × 3 GS` | **6.59 ms** | **152 FPS** | 高质量离线烘焙 |
| 超大规模高精度布料（25 万顶点） | 250,000 顶点 / 498,002 三角面 / ~150 万约束 + 动态角色 BVH + 自碰撞 + 风场 | `8 Substeps × 2 GS` | **14.43 ms** | **69 FPS** | C++ 拓扑初始化仅 `136 ms` |
| 百万顶点极限布料（100 万顶点） | 1,000,000 顶点 / 1,996,002 三角面 / ~998 万约束（Pure `8×2`） | `8 Substeps × 2 GS` | **25.57 ms** | **39 FPS** | 峰值吞吐 **6.24 GCPS** |
| 三百万顶点超极限布料（300 万顶点） | 3,003,289 顶点 / 5,999,648 三角面 / ~3,000 万约束（Pure / Full `8×2`） | `8 Substeps × 2 GS` | **138.3 / 384.0 ms** | **7.2 / 2.6 FPS** | 双后端峰值拉伸精确一致 (`1.803x`) |
| 高密度角色波波头毛发 (`Curves` 62k 根 / 198.4 万点) | 1,536 导发 (`18,432` 点) + 66,583 面蒙皮角色/服装 BVH + 胶囊自碰撞 | `12 Substeps × 4 GS` | **21.69 / 24.40 ms** | **46.1 / 41.0 FPS** | 跨发束泄漏 `0` 根，引导自碰撞提速 `30%–33%`，拉伸 `1.10x` |
| CUDA Liquid v3 满容量海啸 | 276,136 / 300,000 活跃粒子 + 16 个 6-DOF 刚体 + 16 排液口 + 静态 BVH | `5 Substeps × 3 PBF` | **42.91 ms** | **23.3 FPS** | 显存 `+374 MB` / `32.2 M` 子步/秒 |
| Apple M5 原生 Metal Liquid v3（300k 满容量） | 300,000 活跃粒子 + 双向 6-DOF 刚体 + 静态障碍物 + 涡量 + XSPH（Open / Solids / 极限溃坝） | 计数排序 + 连续 `float4` + 合并邻域剔除 | **16.29 / 26.38 / 47.78 ms** | **61.4 / 37.9 / 20.9 FPS** | 相对链表提速 **4.07×–13.33×+**；全量优化再降 **5.2%–10.5%**（24/24 全胜） |
| Apple M5 原生 Metal 布料 / 毛发重负载与极限规模 | 109k 布料 / 668k 发丝 / 252k 极限布料 / 4 万根 132 万点极限毛发 | **32/32 纯原生 Apple MSL** | **152.7 / 93.6 / 541.2 / 566.6 ms** | **6.5 / 10.7 / 1.8 / 1.8 FPS** | 极限规模累计提速 **1.93×（布料）/ 2.70×（1.32M 毛发）**；dylib 瘦身 **-24.8%**（`998 KB`） |
| **Unified XPBD v1.0 布料/毛发（Apple M5）** | 10k / 40k / 109k 布料 & 10k / 40k / 109k 毛发（`2×3`） | 统一 RHI + Slang + Metal 热核覆盖 | **3.48 / 4.25 / 6.17 ms（布）**<br>**0.27 / 0.57 / 2.05 ms（发）** | **162–3700 FPS** | 对比 v0.2.6 原生 MSL 达 **`0.81×–1.05×`**（109k 布快 15%，毛发全线快 11%–19%） |
| **Unified XPBD v1.0 液体+刚体（Apple M5）** | 100k / 200k / 300k（Open & Multi-Solid）+ 动态 BVH + 5 力场 + Vulkan 液体 | 线性 3D 计数排序 + 9-span 连续扫描 | **4.56 / 7.36 / 10.30 ms（Open）**<br>**4.84 / 2.89 / 5.25 ms（Solids）** | **97–346 FPS** | 对比 v0.2.6 M5 极致版 **`0.68×–1.02×`**（5/6 反超），解除 300k/16 硬上限 |
| **Unified XPBD v1.0 极限多物理场混合（Apple M5）** | **500,000 流体粒子 + 50,176 布料顶点 + 4 个 6-DOF 刚体**同子步耦合 | 动态扩容至 `1,048,576` 容量 | **43.0 ms (`1×1`) / 152.3 ms (`2×2`)** | **23.3 / 6.6 FPS** | **0 NaN/Inf**；瀑布/湿布/吊床/风帆 4 场景 Metal & MoltenVK + Validation 0 报错 |

---

## 目录结构

```text
gpu-xpbd-cloth/
├── build.py                         # 自动发现 NVRTC / shaderc(glslc) / MSVC(Clang) 与扩展打包脚本
├── native/
│   ├── platform_dl.h                # 跨平台动态库加载器（Win32 / macOS / Linux）与导出宏
│   ├── shared_types.h               # 主机与设备共享 ABI、逐件配置与后端枚举定义
│   ├── solver_interface.h           # 后端无关拓扑/权重状态与 IGpuSolverBackend 抽象接口
│   ├── cuda_driver.h                # 动态加载 nvcuda/libcuda、多 GPU 优选与页锁定内存封装
│   ├── cuda_backend.h               # NVIDIA CUDA 专属优化后端（SASS + CUgraphExec + 异步 DMA）
│   ├── vulkan_driver.h              # 零 SDK 依赖精简 Vulkan 1.1 计算加载器（含 macOS MoltenVK 扩展支持）
│   ├── vulkan_backend.h             # 通用 Vulkan Compute 后端（双 Arena 池化 + 可复用 VkCommandBuffer）
│   ├── vk_shaders.glsl              # 30 个 GLSL 450 通用计算着色器（兼容 Vulkan 1.1 与 Metal 31 槽上限）
│   ├── metal_apple_kernels.h        # Apple Silicon 专属 MSL 核心前缀和/归约、GS 约束与自碰撞查询内核
│   ├── metal_apple_collider_msl.h   # Apple Silicon 原生 MSL 碰撞体插值、叶节点、法线与 BVH 重拟合内核
│   ├── metal_apple_contact_msl.h    # Apple Silicon 原生 MSL 侧向初始化、接触检测与碰撞响应内核
│   ├── metal_apple_hash_msl.h       # Apple Silicon 原生 MSL 多层级空间哈希计数、散射与定点回写内核
│   ├── metal_apple_constraints_msl.h # Apple Silicon 原生 MSL 软钉/LRA、Jacobi 约束求解与共享约束数学
│   ├── metal_apple_dynamics_msl.h   # Apple Silicon 原生 MSL 空气动力学/空间力场、预测与速度更新内核
│   ├── metal_apple_volume_msl.h     # Apple Silicon 原生 MSL 封闭体积/气压约束累加、分母与梯度回写内核
│   ├── metal_backend.h              # macOS Apple Silicon 纯原生 Metal 后端（32/32 单库编译 + UMA 零拷贝 + 严格校验 MTLBinaryArchive）
│   ├── metal_backend_stub.h         # 跨平台兼容转发头
│   ├── topology_prep.h              # 逐件隔离 UV 焊接、封闭体积检测、二面角铰链提取、Welsh-Powell 图着色与测地线 Dijkstra
│   ├── collider_bvh.h               # 3 轴 8-Bin SAH BVH 构建器与无死锁逐层重拟合索引
│   ├── kernels.cu                   # 29 个类型化参数 CUDA 设备核函数
│   ├── solver_host.cpp              # 多后端路由（Auto / CUDA / Metal / Vulkan）与 C ABI 导出
│   ├── embedded_kernels.h           # 自动生成的内嵌 sm_89 CUBIN 与 compute_80 PTX 头文件
│   ├── embedded_spirv.h             # 自动生成的内嵌 30 个 Vulkan SPIR-V 字节码头文件
│   ├── embedded_msl.h               # 保留的历史参考 MSL 头文件（macOS 常规构建已不再依赖或生成）
│   ├── fluid_types.h                # CUDA / Metal Liquid v3 C ABI (v3) 与粒子/6-DOF 刚体/喷口结构体定义
│   ├── fluid_kernels.cu             # CUDA XPBD 液体核函数（Poly6/Spiky、涡量、XSPH、BVH 与 6x6 Schur 刚体耦合）
│   ├── fluid_cuda_backend.h         # Windows / Linux CUDA Driver 液体执行后端
│   ├── fluid_metal_common_msl.h     # macOS Apple Silicon 液体共享数学、BVH 与紧凑 ABI 结构定义（MSL 3.0）
│   ├── fluid_metal_particles_msl.h  # Apple Silicon 计数排序、连续 float4 邻域遍历与粒子核函数
│   ├── fluid_metal_bodies_msl.h     # Apple Silicon SIMD-group atomic_float 6-DOF 刚体耦合核函数
│   ├── fluid_metal_backend.h        # macOS 原生 Metal 液体宿主后端（UMA 零拷贝 + 单串行 Encoder）
│   └── fluid_host.cpp               # 跨后端液体会话管理、网格 SDF/惯量张量预计算与 C ABI 导出
├── addon/
│   └── gpu_xpbd_cloth/             # Blender 5.3 标准 Extension 包
│       ├── blender_manifest.toml
│       ├── __init__.py
│       ├── fluid.py                 # CUDA / Metal 液体面板、模态烘焙、OpenVDB 液面几何节点与快捷建景算子
│       ├── geonodes.py              # 原版风格几何节点组（GPU Cloth / Hair Dynamics / Collider / Pin）与时间轴实时引擎
│       ├── i18n.py                  # 中英双语国际化引擎（原生 bpy.app.translations + 独立界面语言切换）
│       ├── presets.py               # 6 组物理标定面料预设
│       ├── properties.py            # Object / Scene RNA 属性组与插件偏好设置
│       ├── operators.py             # 非阻塞模态可取消 Bake / Live Drape / ShapeKey / 多后端 Benchmark
│       ├── ui.py                    # 3D 视口 N 面板 -> GPU Cloth 界面（含后端切换、中英语言弹窗与缺失顶点组告警）
│       ├── locales/
│       │   ├── __init__.py
│       │   └── zh_hans.py           # 简体中文完整词条字典（覆盖全部面板、属性、工具提示与自检报告）
│       ├── core/
│       │   ├── binding.py           # 跨平台 ctypes 绑定、ABI 校验与多后端会话封装
│       │   ├── hair_guides.py       # 高密度 Curves 毛发分层 FPS 导发采样与 k=3 最近邻绑定生成
│       │   ├── fluid_binding.py     # CUDA / Metal Liquid v3 ctypes 绑定与零拷贝步进封装
│       │   ├── fluid_scene.py       # 液体域体素采样、多发射源/排液口采样与 6-DOF 关键帧写回
│       │   ├── mac_adapter.py       # 跨平台动态库命名与 macOS MoltenVK / Metal 适配入口
│       │   ├── diagnostics.py       # 尺度无关碰撞体预检与 GPU 加速烘焙稳定性自检器 (StabilityMonitor)
│       │   ├── extractor.py         # 单遍批量顶点组提取与网格/缝合边/碰撞体向量化采样
│       │   ├── pc2_io.py            # 流式 .pc2 写入与非破坏性修改器栈编排
│       │   ├── realtime.py          # 迟滞防抖自适应帧率控制器与 3D 射线软钉抓拽会话
│       │   └── session.py           # Bake 与 Live Drape 共享的统一多件套/骨骼模拟会话 (SimulationSession)
│       └── bin/
│           ├── gpu_xpbd.dll         # Windows 布料/毛发原生动态库（CUDA + Vulkan）
│           ├── gpu_xpbd_fluid.dll   # Windows CUDA 液体原生动态库（Fluid ABI v3）
│           ├── libgpu_xpbd.dylib    # macOS arm64 布料/毛发原生动态库（Metal + Vulkan）
│           └── libgpu_xpbd_fluid.dylib # macOS arm64 原生 Metal 液体动态库（Fluid ABI v3）
└── tests/
    ├── test_blender53_e2e.py                       # 19 阶段 Blender 5.3 主端到端测试
    ├── test_cloth_coarse_and_penetration_e2e.py    # 3 阶段初始深穿插/口袋内衬、粗网格自碰撞与跨尺度哈希测试
    ├── test_collider_component_partition_e2e.py    # 闭合碰撞组件分区与多宿主毛发内衬掩码端到端测试
    ├── test_hair_e2e.py                            # 毛发 Curves 导发蒙皮、Groom 引导阶段/外部导发、Schema 10 与防抖端到端测试
    ├── test_cuda_liquid_e2e.py                     # 10 阶段 CUDA / Metal Liquid v3 全链路端到端测试
    └── test_metal_extreme_stress.py                # Apple Silicon Metal 布料/毛发/液体极限规模压力与 A/B 验证测试
```

---

## 构建、安装与使用

### 1. 从源码构建与打包

```powershell
python build.py --package
```

### 2. 安装到 Blender 5.3

命令行一键安装并启用：

```powershell
blender --command extension install-file -r user_default -e "dist/gpu_xpbd_cloth-0.2.6-windows_x64.zip"
```

或在 Blender 5.3 界面打开 **Edit > Preferences > Get Extensions > 右上角下拉菜单 > Install from Disk...** 选择 `.zip` 包。

### 3. 快速上手流程

1. 在 3D 视口按 `N` 打开侧边栏，切换到 **GPU Cloth（GPU 布料）** 标签页（默认自动跟随 Blender 中英文设置；也可点击右上角地球图标 `🌐` 独立切换 **简体中文 / English**，或点击计时器图标运行 10k 顶点基准测试）。
2. 选中角色身体网格，将角色设为 **Collision Obstacle (`COLLIDER`)**（或在服装碰撞面板直接指定 `Body Collider` 对象/集合）。若碰撞体存在截断手腕开口或过粗三角面，面板将自动显示拓扑提示并启用开口安全模式。
3. 选中服装网格，设为 **Cloth Garment (`CLOTH`)**：
   - 在 **Fabric & Solver Quality** 选择面料预设（如 `Pleated Skirt / Wool` 或 `Silk / Chiffon`）。
   - 在 **Skinned Pins & LRA Tethers** 选择腰头/领口/肩部固定顶点组（`Pin Vertex Group`）。
   - 点击 **Bake GPU Cache (.pc2)** 高速烘焙时间轴动画；烘焙完成后查看面板顶部的 **Stability PASS / WARNING** 自检报告（最大边长拉伸比与抖动顶点数）。

#### 几何节点工作流（与 Blender 原版 XPBD 操作一致）
- **添加修改器**：在 `添加修改器 > 物理`（或侧边栏快捷栏）直接添加 **`GPU Cloth Dynamics`**（布料）与 **`GPU Collider`**（碰撞体）；若物体已有原版 CPU `Cloth Dynamics` 修改器，可一键切换至 GPU。
- **节点编辑器内连线**：在几何节点编辑器按 `Shift + A > 模拟 (Simulation)` 插入 **`GPU Cloth Dynamics`**、**`GPU Collider`** 或 **`GPU Pin Positions`**，支持上游程序化生成网格、用 Field 场连线驱动 `Pin Group` / `Stretchiness` / `Bendiness` / `Friction` / `Collision Radius`，向后游节点输出解算后 `Geometry` 与 `Residual Error`（拉伸比场），并支持按**空格键直接播放时间轴实时 GPU 解算**或一键烘焙 `.pc2` 缓存。

#### CUDA / Metal 液体（v3 深化预览）

液体通过独立原生 GPU 模块（Windows/Linux: `gpu_xpbd_fluid.dll`/`.so` CUDA Driver；macOS Apple Silicon: `libgpu_xpbd_fluid.dylib` 原生 MSL 3.0，共享 ABI v3）在 GPU 上解算：包含空间哈希网格/计数排序连续邻域搜索、Poly6 密度 + Spiky 梯度单边 XPBD 约束、近距防聚团排斥、涡量约束（Vorticity Confinement）、XSPH 速度平滑、**任意三角网格静态障碍物 BVH 碰撞**、**6-DOF 多刚体浮力与旋转力矩双向耦合（$6\times 6$ Schur 补精确求解）**，以及**连续发射源（Inflow）与排液口（Outflow）无锁槽位回收**。不调用 Blender 的 CPU 流体求解器，也不改变现有布料 ABI 或后端选项。

1. 保存 `.blend`，在目标起始帧准备液体源（闭合无自交网格）或连续发射源（网格喷口）。打开 `N > GPU 布料 > CUDA / Metal 液体`，点击「液体域」旁的立方体按钮创建无旋转盒形容器。
2. **连续发射与排液**：点击「发射源」或「排液口」旁的快捷按钮（或指定自定义网格/空物体）。发射源支持按物体朝向定向喷射与结束帧控制，排液口自动回收粒子槽位供发射源循环复用，预览版单次上限最高 **300,000** 粒子。
3. **静态障碍物与 6-DOF 多浮体**：可指定任意静态三角网格（滑道、台阶、漏斗等，自动区分闭合实体与双面薄壳）作为障碍物；「6-DOF 浮体」与「多浮体集合」支持最多 **16** 个球形空物体或任意闭合流形网格（小船、木板、浮标等），自动积分精确四面体体积、质心、$3\times 3$ 转动惯量与局部 3D SDF，输出位置与四元数旋转关键帧并保留原网格材质与 UV。
4. 点击「烘焙 CUDA / Metal 液体」（`Esc` 可随时取消并自动清理临时文件）。烘焙生成独立缓存物体与 `.pc2` 缓存，可通过 `XPBD Liquid Display` 修改器切换粒子点云与 OpenVDB 平滑液面网格（含 `Surface Smooth` 平滑迭代控制）。

Windows/Linux 要求 NVIDIA CUDA Compute Capability 7.5+（RTX 20 / 30 / 40 / 50 系列）；macOS 要求 Apple Silicon（M1–M5+，原生 Metal 3.0+）。只重建液体模块与运行自动化测试（不改布料二进制）：

```powershell
python build.py --fluid-only
blender -b --factory-startup --python-exit-code 1 --python tests/test_cuda_liquid_e2e.py
```

### 4. Unified XPBD World 多物理场工作流与自动化测试

在 3D 视口按 `N` 打开 **GPU Cloth > Unified XPBD World（统一物理世界）** 面板：
- 将场景对象分别指定统一角色：`CLOTH` / `HAIR` / `FLUID_SOURCE` / `FLUID_INFLOW` / `FLUID_OUTFLOW` / `RIGID_DYNAMIC` / `COLLIDER`（布料/毛发还可通过 `rigid_attach_target` 附着在动态刚体上，实现风帆拉船等双向机构）；
- 在耦合矩阵面板按需启用 `Fluid ↔ Cloth`、`Fluid ↔ Hair`、`Cloth ↔ Rigid`、`Hair ↔ Rigid` 及物理浸湿倍率；
- 开启 **Live Unified Playback** 直接在时间轴按空格键实时播放多物理场双向耦合（含 `xpbd_wetness` 湿布属性与 OpenVDB 实时液面），或点击 **Bake Unified World** 统一烘焙 `.pc2` 缓存与 6-DOF 刚体关键帧。

```bash
# 仅构建 Unified World (Slang -> MSL/SPIR-V/CUDA + libgpu_xpbd_world)
python3 build.py --world-only --offline

# 完整构建与打包 Blender 5.3 扩展包
python3 build.py --offline --package

# 运行全部 Unified XPBD v1.0 原生测试（含 Metal Validation）与 Blender 5.3 E2E
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 python3 tests/test_world_phase0.py
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 python3 tests/test_world_phase1a_cloth_hair.py
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 python3 tests/test_world_phase1b_fluid_rigid.py
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 python3 tests/test_world_phase2a_coupling.py
blender -b --factory-startup --python-exit-code 1 --python tests/test_blender53_unified_world_e2e.py
blender -b --factory-startup --python-exit-code 1 --python tests/test_blender53_e2e.py
```
