# GPU XPBD World — Blender 5.3+ 统一多物理场 GPU XPBD 引擎扩展 (v1.0.0)

专为 **Blender 5.3+** 打造的原生 GPU 统一多物理场物理引擎扩展（Extension），基于单一核心库 **`libgpu_xpbd_world`（C ABI `v10000`）**、**薄 Compute RHI（Apple Silicon Metal / NVIDIA CUDA / Vulkan 1.1+）** 与 **Slang 单源着色器管线（63 个统一计算内核 + Apple Silicon 热核覆盖）**，实现布料、毛发、液体与 6-DOF 刚体的**同子步双向耦合**。

- **零外部运行时依赖**：构建期通过 `tools/fetch_slang.py` 与 `tools/compile_shaders.py` 从单一 `.slang` 源预编译生成内嵌 **MSL 3.0**、**SPIR-V 1.3** 与 **CUDA C++**，终端用户安装 `.zip` 扩展包即可开箱运行，无需安装 CUDA Toolkit、Xcode Metal Toolchain、Vulkan SDK 或任何第三方 Python 库。
- **Apple Silicon（macOS arm64 默认首选）**：原生 `Metal.framework`、单 `MTLLibrary` 运行时编译、验证模式隔离的严格 `MTLBinaryArchive`、Tracked Serial 单 `MTLComputeCommandEncoder`、UMA `MTLResourceStorageModeShared` 零拷贝视图与 M5 专属热核覆盖。
- **NVIDIA（Windows / Linux 默认首选）**：动态加载 `nvcuda.dll` / `libcuda`、NVRTC PTX/CUBIN 模块加载、`CUgraphExec` 整帧提交与页锁定异步 DMA。
- **AMD / Intel / 跨厂商（Vulkan 1.1+ 通用路径）**：动态加载 `vulkan-1.dll` / `libvulkan` / `MoltenVK` 运行内嵌 SPIR-V 1.3 计算管线，**严格零 `float32` 原子扩展依赖**（采用有符号定点原子累加，布料/毛发/液体/耦合全支持）。

---

## 核心架构与物理特性

1. **统一多物理场状态与无上限动态池（`XpbdWorld` / C ABI `v10000`）**
   - 所有物理实体共享动态 `2×` 扩容的 GPU SoA `ParticlePool`、`RigidBodyPool`、`ConstraintBank`（原生具备可写 `rest_state` 与 `ACTIVE | TENSION_ONLY | BROKEN` 掩码，为后续撕裂/塑性与四面体软体零侵入扩展就绪），彻底突破历史 30 万液体粒子与 16 刚体硬上限。
   - **共享动态 SAH BVH（`DynamicSAHBVH`）**：3 轴 8-Bin SAH 构建、角度加权伪法线、逐层无死锁 GPU 重拟合、静止/刚体免重拟合快路径与逐子步表面速度 `v_obs` 插值——布料、毛发、液体、刚体全部共享，使液体原生获得动画/骨骼形变障碍物碰撞能力。
   - **共享 GPU 空间力场（`ForceFieldPool`）**：统一评估 Blender 原生 5 种力场（`Wind` / `Force` / `Vortex` / `Turbulence` / `Harmonic`），同时作用于布料、毛发、液体与刚体。
2. **布料与毛发求解器（`ClothHairModule`）**
   - 逐件隔离 Split-UV 接缝焊接与渲染顶点散射、松散边版片缝合（Pattern Sewing）、Welsh-Powell 图着色 Gauss-Seidel 拉伸（含单边只抗拉双内对角线）与对称 4 顶点二面角弯曲（Dihedral Bending）+ 约束空间瑞利阻尼。
   - 6 路逐顶点权重贴图（Stretch / Bend / Friction / Thickness / Mass / Shrink）、软/硬 Pin、弹性感知测地线 LRA Tethers、空气动力学、开放面气压与并行封闭网格全局 XPBD 体积守恒、并行前缀和空间哈希自/跨件碰撞、帧末 $O(E)$ 并行原子最大拉伸残差（`xpbd_residual_error`）。
   - 毛发弹性杆（根部刚度、形态保持、发梢渐细）与 Groom `Guide-Proxy` 导发切线蒙皮。
3. **PBF-XPBD 液体与无上限 6-DOF 刚体（`FluidRigidModule`）**
   - 线性 3D 域计数排序网格 + 256 线程并行前缀和 + 连续 `float4` 9-span 邻域扫描（零哈希冲突，先做单分支支撑半径/自槽剔除再求梯度）。
   - Poly6 密度 + Spiky 梯度单边 XPBD 约束、近距防聚团排斥、合并后处理 XSPH + 涡量增强（Vorticity Confinement）、无锁连续发射源（Inflow）与排液口（Outflow）槽位回收。
   - 任意闭合流形网格自动精确积分四面体体积、质心、$3\times 3$ 转动惯量与局部 3D SDF，通过 6×6 对称 Schur 补 Cholesky 求解器完成双向浮力与旋转力矩耦合。
4. **同子步多物理场双向耦合（`CouplingModule`）**
   - **液体 ↔ 布料 / 毛发**：空间宽相重心投影（动量守恒 + 柔度正则化 + 质量比钳制）+ 双向阻力/浮力 + **物理浸湿 `xpbd_wetness`**（实时增重下垂并写出逐顶点浮点属性供 Shader Nodes 渲染湿布质感）。
   - **布料 / 毛发 ↔ 6-DOF 动态刚体**：布料/毛发接触与刚体附着约束（`xpbd_attach_particles_to_rigid`）统一累加进刚体 6×6 Schur 矩阵同子步求解（如布料吊床零穿透兜重球、风帆拉动水中浮船）。
5. **Blender 5.3 统一工作流（`GPU XPBD` 面板 + Geometry Nodes）**
   - 统一对象角色：`CLOTH` / `HAIR` / `FLUID_SOURCE` / `FLUID_INFLOW` / `FLUID_OUTFLOW` / `RIGID_DYNAMIC` / `COLLIDER`。
   - 原生风格 Geometry Nodes（`GPU Cloth Dynamics` / `GPU Hair Dynamics` / `GPU Collider` / `GPU Pin Positions` + `XPBD Liquid Display` OpenVDB 平滑液面）、时间轴空格键实时多物理场耦合播放、Live Drape + `Ctrl+LMB` 3D 视口抓拽塑形、非阻塞模态可取消统一烘焙（`.pc2` + 6-DOF 刚体关键帧 + `StabilityMonitor` 自检）、6 组面料/毛发预设与中英双语界面。

---

## Apple M5 实测性能基准（macOS arm64 / Blender 5.3.0）

| 测试负载 | 规模与配置 | 单帧耗时 | 等效帧率 | 验证指标 |
| --- | --- | ---: | ---: | --- |
| **Cloth 10k / 40k / 109k** (`2×3`) | 统一 Slang + Metal 热核覆盖 | **3.48 / 4.25 / 6.17 ms** | **287 / 235 / 162 FPS** | 较旧 v0.2.6 原生 MSL `1.02× / 1.05× / 0.85×` |
| **Hair 10k / 40k / 109k** (`2×3`) | 弹性杆 + 根部刚度 + 碰撞 | **0.27 / 0.57 / 2.05 ms** | **3700 / 1750 / 488 FPS** | 全线反超旧版 `11%–19%` (`0.81×–0.89×`) |
| **Fluid 100k / 200k / 300k（Open）** | 线性 3D 计数排序 + 9-span 邻域 | **4.56 / 7.36 / 10.30 ms** | **219 / 136 / 97 FPS** | 较旧版 `0.865× / 0.931× / 1.023×`，支持动态 BVH + 5 力场 + Vulkan |
| **Fluid 100k / 200k / 300k（Multi-Solid）** | 含 6-DOF 刚体 + 涡量 + XSPH | **4.84 / 2.89 / 5.25 ms** | **207 / 346 / 190 FPS** | 全线反超旧版 `11.9%–32.5%` (`0.675×–0.881×`) |
| **Blender 10k 布料内建基准** | Blender 5.3 `gpuxpbd.benchmark_gpu` | **4.34 ms** | **230 FPS** | UMA 零拷贝 + 0 抖动 |
| **极限多物理场混合压测** | **500k 流体 + 50k 布料 + 4 动态 6-DOF 刚体** | **43.95 ms (`1×1`) / 159.88 ms (`2×2`)** | **22.8 / 6.3 FPS** | 动态扩容至 `1,048,576` 容量，**0 NaN/Inf** |

---

## 目录结构

```text
gpu-xpbd-cloth/
├── build.py                                  # Unified XPBD v1.0 构建与扩展打包脚本（Slang -> MSL/SPIR-V/CUDA）
├── tools/
│   ├── fetch_slang.py                        # 按平台自动下载/校验构建期 slangc（零用户运行时依赖）
│   └── compile_shaders.py                    # Slang 跨三后端编译、反射布局校验与热核覆盖合并器
├── shaders/
│   ├── common/                               # platform, bvh, force_fields, spatial_hash, counting_sort, cloth_hair_*
│   ├── modules/                              # 63 个单源 Slang 计算内核（cloth_hair_*, fluid_*, coupling_surface, shared_acceleration）
│   └── overrides/metal/                      # Apple Silicon 热点内核覆盖（distance/bend/pins/fluid_grid/density/post）
├── native/
│   ├── include/xpbd_world_capi.h             # 句柄化 C ABI v10000 唯一公开头文件（19 导出）
│   ├── rhi/                                  # rhi.h, rhi_metal.mm, rhi_vulkan.cpp, rhi_cuda.cpp + 动态驱动加载头
│   ├── core/                                 # world.{h,cpp}, pools.h, shared_bvh.h, counting_sort_grid.h, sdf_inertia.h, topology_prep.h
│   ├── modules/                              # module_interface.h, cloth_hair_module, fluid_rigid_module, coupling_module
│   └── generated/                            # 构建期生成的 world_shaders_{msl,spirv,cuda}.h（gitignored）
├── addon/gpu_xpbd_cloth/                     # Blender 5.3 Extension 包 (v1.0.0)
│   ├── blender_manifest.toml
│   ├── __init__.py
│   ├── properties.py                         # Scene 级 XPBD World 与 Object 级统一物理角色/权重/刚体属性
│   ├── presets.py                            # 6 组面料与毛发物理预设
│   ├── geonodes.py                           # GPU Cloth/Hair Dynamics / Collider / Pin 节点组与时间轴引擎
│   ├── operators.py / world_operators.py     # Unified World 烘焙、Live Drape/3D 抓拽、快捷建景与 GPU 基准
│   ├── ui.py / world_ui.py                   # 统一 GPU XPBD 侧边栏面板
│   ├── i18n.py & locales/zh_hans.py          # 中英双语完整国际化字典
│   ├── core/                                 # world_binding, world_session, extractor, fluid_scene, hair_guides, diagnostics, realtime, pc2_io, mac_adapter
│   └── bin/                                  # libgpu_xpbd_world.dylib + libMoltenVK.dylib（macOS arm64）
└── tests/
    ├── test_world_phase0.py                  # RHI、Slang 跨后端等价、热核覆盖、动态池、BinaryArchive 与 Validation
    ├── test_world_phase1a_cloth_hair.py      # Cloth/Hair 完整物理套件（Metal + MoltenVK + Validation）
    ├── test_world_phase1b_fluid_rigid.py     # PBF 液体 + 动态 BVH + 5 力场 + 24 刚体 SDF + 320k 扩容（Metal + MoltenVK）
    ├── test_world_phase2a_coupling.py        # 瀑布湿布/长发漂浮/吊床兜球/风帆拉船 + 550k 极限混合压测
    └── test_blender53_unified_world_e2e.py   # 6 阶段 Blender 5.3 Headless 全链路 E2E（GN/Groom/OpenVDB/耦合烘焙/实时播放）
```

---

## 构建、安装与测试

```bash
# 1. 构建并打包 Blender 5.3 扩展包（首次运行将自动拉取缓存 slangc；离线加 --offline）
python3 build.py --package

# 2. 安装到 Blender 5.3
blender --command extension install-file -r user_default -e "dist/gpu_xpbd_cloth-1.0.0-macos_arm64.zip"

# 3. 运行全部 5 套 v1.0 自动化测试（含 Metal API & Shader Validation）
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 python3 tests/test_world_phase0.py
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 python3 tests/test_world_phase1a_cloth_hair.py
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 python3 tests/test_world_phase1b_fluid_rigid.py
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 python3 tests/test_world_phase2a_coupling.py
blender -b --factory-startup --python-exit-code 1 --python tests/test_blender53_unified_world_e2e.py
```
