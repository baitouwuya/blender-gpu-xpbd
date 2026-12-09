# GPU XPBD World — Blender 5.3+ 统一多物理场 GPU XPBD 引擎扩展 (v1.0.6 + RFC Phase 3)

专为 **Blender 5.3+** 打造的原生 GPU 统一多物理场物理引擎扩展（Extension），基于单一核心库 **`libgpu_xpbd_world` / `gpu_xpbd_world.dll`（C ABI `v10000`，Phase 3 能力掩码 `0x7F`）**、**薄 Compute RHI（Apple Silicon Metal / NVIDIA CUDA / Vulkan 1.1+）** 与 **Slang 单源着色器管线（84 个统一计算内核 + 31 个 CUDA 直传参数热核 + Apple Silicon 热核覆盖）**，实现**布料（含塑性/撕裂）、毛发（含 Cosserat 扭转）、四面体 Neo-Hookean 软体（含 GPU 软体间表面碰撞）、PBF 液体与 6-DOF 刚体/关节**的同子步统一求解与双向耦合。

- **零外部运行时依赖**：构建期通过 `tools/fetch_slang.py` 与 `tools/compile_shaders.py` 从单一 `.slang` 源预编译生成内嵌 **MSL 3.0**、**SPIR-V 1.3** 与 **CUDA C++ / NVRTC `compute_80` PTX + `sm_89` CUBIN**，终端用户安装 `.zip` 扩展包即可开箱运行，无需安装 CUDA Toolkit、Xcode Metal Toolchain、Vulkan SDK 或任何第三方 Python 库。
- **Apple Silicon（macOS arm64 默认首选）**：原生 `Metal.framework`、单 `MTLLibrary` 运行时编译、验证模式隔离的严格 `MTLBinaryArchive`、Tracked Serial 单 `MTLComputeCommandEncoder`、UMA `MTLResourceStorageModeShared` 零拷贝视图与 M5 专属热核覆盖。
- **NVIDIA（Windows / Linux 默认首选）**：动态加载 `nvcuda.dll` / `libcuda`、构建期内嵌 `sm_89` 原生 SASS CUBIN（零首帧 JIT）+ `compute_80` PTX 兜底、**31 个直传参数 CUDA 热核覆盖**（跳过 `__constant__` H2D 拷贝）与双独立页锁定内存复用池。
- **AMD / Intel / 跨厂商（Vulkan 1.1+ 通用路径）**：动态加载 `vulkan-1.dll` / `libvulkan` / `MoltenVK` 运行内嵌 SPIR-V 1.3 计算管线，具备持久化磁盘 `VkPipelineCache`、批次内 Descriptor Set 签名缓存与 8 槽 Staging Pool，**严格零 `float32` 原子扩展依赖**（32-bit float-bit CAS 精确体积累加 + Q11.20 饱和 CAS，图着色内核零原子）。

---

## 核心架构与物理特性

1. **统一多物理场状态与无上限动态池（`XpbdWorld` / C ABI `v10000`）**
   - 所有物理实体共享动态 `2×` 扩容的 GPU SoA `ParticlePool`、`RigidBodyPool`、`ConstraintBank`、`TetPool`、`RigidJointPool` 与 `CosseratRodPool`，配备全局无活跃映射变更守卫与 64 位 `topology_epoch`，彻底突破历史粒子与刚体数量硬上限。
   - **共享动态 SAH BVH（`DynamicSAHBVH`）**：3 轴 8-Bin SAH 构建、角度加权伪法线、逐层无死锁 GPU 重拟合、静止/刚体免重拟合快路径与逐子步表面速度 `v_obs` 插值——布料、毛发、软体、液体、刚体全部共享。
   - **共享 GPU 空间力场（`ForceFieldPool`）**：统一评估 Blender 原生 5 种力场（`Wind` / `Force` / `Vortex` / `Turbulence` / `Harmonic`），支持相位掩码独立控制。
2. **布料与毛发求解器（`ClothHairModule` + Phase 3 塑性/撕裂 & Cosserat 扭转）**
   - 逐件隔离 Split-UV 接缝焊接与渲染顶点散射、松散边版片缝合（Pattern Sewing）、Welsh-Powell 图着色 Gauss-Seidel 拉伸与对称 4 顶点二面角弯曲 + 排序 1-Ring 拓扑邻接 CSR 自碰撞过滤 + 精确闭壳体积守恒。
   - **布料塑性与增量零全量回读撕裂**：支持有界拉伸/折痕塑性蠕变；撕裂采用 GPU 并行标记 + 有序预算接收 + 帧提交后宿主机增量拓扑分裂（仅回读 `<1 KB` 断裂列表、几何余量粒子容量、基于图论不变量的 $O(\text{degree})$ 局部脏约束原地修补与耦合/附着重基准）。
   - **传统发丝杆与 Cosserat 扭转毛发**：既保留 `ids.z == ids.w` 弹性杆弯曲（支持 **Schema 11 Groom `Guide-Proxy`**：`xpbd_bind_u` / 物理弧长参数化、向导脊线仿射平滑、外部向导曲线 `guide_curves_object` 与宽基线参考根防翻转），又支持可选开启 **Cosserat 材质标架四元数**（Bishop 标架 + Darboux 拉伸-剪切 / 弯曲-扭转奇偶着色投影，独立弯曲/扭转柔度，真扭转回弹）。
   - **雕塑发绺**：同一 `xpbd_structure_id` 的渲染发丝由按截面拟合的单条宏观导发驱动。导发使用跨两段和三段的局部静止弦长约束（`XPBD_HAIR_FLAG_REST_CHORDS`），整束共享运动标架。直立、低速时，小形变恢复加快。倾斜或大幅摆动时恢复增益平滑退回基础值。
3. **四面体软体 FEM（`SoftBodyModule` · Macklin & Müller 2021 Stable Neo-Hookean）**
   - 采用无 `log(J)` 奇点的 Stable Neo-Hookean 双约束（静水体积 $C_H = \det(F) - \gamma$ 与偏应变 $C_D = \|F\|_F$），双精度 $D_m^{-1}$ 与共享顶点 Welsh-Powell 图着色零原子求解，支持 100% 拍扁翻转完全恢复；共享 `ParticlePool`、力场、动态 BVH 与地面碰撞；Blender 侧支持直读 `xpbd_tet_indices` 与奇偶交替共形 5-四面体 Kuhn 体素剖分。
4. **PBF-XPBD 液体、无上限 6-DOF 刚体与通用 6-DOF 关节（`FluidRigidModule` + `RigidJointModule`）**
   - 线性 3D 域计数排序网格 + 256 线程并行前缀和 + 连续 `float4` 9-span 邻域扫描、Poly6/Spiky XPBD 不可压投影、合并 XSPH + 涡量增强、无锁发射源/排液口与任意闭合网格 SDF + 6×6 对称 Schur 补双向浮力耦合。
   - **通用 6-DOF 刚体关节（Müller et al. 2020 XPBD）**：支持 `FIXED` / `BALL` / `HINGE` / `SLIDER` / `DISTANCE` / `GENERIC_6DOF` 全部 6 类关节（含旋转坐标系 Jacobian、各轴限位/球铰锥限、马达驱动、按刚体对图着色零原子求解、力/力矩断裂阈值、批量快照回读与刚体注销级联回收）。
5. **同子步多物理场双向耦合（`CouplingModule`）与 Blender 5.3 统一工作流**
   - 液体 ↔ 布料/毛发（动量守恒重心投影 + 阻力/浮力 + 物理浸湿 `xpbd_wetness`）、布料/毛发 ↔ 6-DOF 动态刚体（Schur 补同子步求解 + 粒子附着）。
   - 统一对象角色：`CLOTH` / `HAIR` / `SOFT_BODY` / `FLUID_SOURCE` / `FLUID_INFLOW` / `FLUID_OUTFLOW` / `RIGID_DYNAMIC` / `RIGID_JOINT` / `COLLIDER`，配备原生风格 Geometry Nodes、实时播放/抓拽、统一烘焙、6 组预设、Phase 3 一键演示场景与完整中英双语界面。

---

## RTX 4090 实测性能基准（Windows x64 · CUDA `sm_89` / Vulkan `SPIR-V 1.3`）

| 测试负载 | 规模与配置 | CUDA (`sm_89`) | Vulkan (`SPIR-V 1.3`) | 验证指标 |
| --- | --- | ---: | ---: | --- |
| **Cloth `10k / 40k / 109k`** | `2×3`（31 热核 + 持久化管线缓存） | **1.69 / 1.58 / 1.93 ms** | **0.85 / 0.90 / 1.25 ms** | `519–1,170 FPS`，`0 NaN` |
| **Cloth `100k` 塑性 / `40k` 撕裂风暴** | 拉伸+折痕塑性 (`2×3`) / 25 帧狂撕 (`19,200` 断) | **2.56 ms / 14.85 ms** | **1.48 ms / 7.12 ms** | 增量零全量回读提速 `19.5×–40.4×`，邻居漂移 `0.0000 mm` |
| **Tet Neo-Hookean FEM `10k / 50k / 500k`** | `507,840` 四面体 / `108k` 顶点 (`2×3`) | **3.96 / 3.94 / 4.41 ms** | **2.22 / 2.44 / 2.86 ms** | 峰值 **`10.66 亿 tet·it/s`**，`V/V0 = 0.9998`，`0` 翻转 |
| **6-DOF 刚体关节 `64` 链 / `2,048` 混合** | `8×6` 悬垂球链 / `4×6` 2,048 刚体+关节 | **1.30 ms / 1.00 ms** | **0.93 ms / 1.08 ms** | 64 链最大锚点漂移 `0.685 mm`，2,048 关节 **`999 FPS`** |
| **Cosserat 扭转毛发 `50k / 500k` 段** | `33,334` 根 3D 螺旋发丝 / `500,010` 标架 (`2×3`) | **0.53 / 1.19 ms** | **0.32 / 1.28 ms** | 峰值 **`25.32 亿 seg·it/s`**，`max‖q‖-1 = 1.79e-07` |
| **Fluid `500k / 1.50M` Unbounded** | 线性 3D 计数排序 (`1×1`) | **0.33 / 2.07 ms** | **0.39 / 2.10 ms** | 峰值 `15.1 亿` 粒子子步/秒 |
| **275k Phase 3 全物理超级混合场景** | `200k` 液 + `50.8k` Tet + `50k` Cosserat + `10k` 撕裂布 + `64` 关节刚体 | **8.25 ms (`1×1`) / 19.27 ms (`2×2`)** | **10.59 ms (`1×1`) / 23.43 ms (`2×2`)** | **`121.2 FPS` (`1×1`)**，双后端 `wet = 0.533`，`0 NaN` |
| **300 帧混合耐力 / 30 轮启停** | 四大 Phase 3 物理同场 (`2×3`) | **6.61 → 6.75 ms (`150 FPS`)** | — | 零衰减，30 轮交替启停 **0 显存泄漏** |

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
blender-gpu-xpbd/
├── build.py                                  # Unified XPBD v1.0 构建与扩展打包脚本（Slang -> MSL/SPIR-V/CUDA）
├── tools/
│   ├── fetch_slang.py                        # 按平台自动下载/校验构建期 slangc（零用户运行时依赖）
│   └── compile_shaders.py                    # Slang 跨三后端编译、反射布局校验与热核覆盖合并器
├── shaders/
│   ├── common/                               # platform, phase3_contract, bvh, force_fields, spatial_hash, counting_sort, cloth_hair_*
│   ├── modules/                              # 84 个单源 Slang 计算内核（cloth_hair_*, fluid_*, coupling_*, soft_body_*, rigid_joint_*, cosserat_rods）
│   └── overrides/
│       ├── cuda/                             # 31 个直传参数 CUDA 热核覆盖（cloth_hair_hot, fluid_hot, phase3_hot）
│       └── metal/                            # Apple Silicon 热点内核覆盖（distance/bend/pins/fluid_grid/density/post）
├── native/
│   ├── include/xpbd_world_capi.h             # 句柄化 C ABI v10000 唯一公开头文件（含 Phase 3 附加导出与能力查询）
│   ├── rhi/                                  # rhi.h, rhi_metal.mm, rhi_vulkan.cpp, rhi_cuda.cpp + 动态驱动加载头
│   ├── core/                                 # world.{h,cpp}, pools.h, shared_bvh.h, counting_sort_grid.h, sdf_inertia.h, topology_prep.h, tet_prep.h, joint_prep.h, phase3_cloth_hair_prep.h
│   ├── modules/                              # module_interface.h, cloth_hair_module, soft_body_module, fluid_rigid_module, coupling_module, rigid_joint_module
│   └── generated/                            # 构建期生成的 world_shaders_{msl,spirv,cuda}.h（gitignored）
├── addon/gpu_xpbd_world/                     # Blender 5.3 Extension 包 (v1.0.6 + Phase 3, id=gpu_xpbd_world)
│   ├── blender_manifest.toml
│   ├── __init__.py
│   ├── properties.py                         # Scene 级 XPBD World 与 Object 级统一物理角色/软体/关节/塑性撕裂/Cosserat 属性
│   ├── presets.py                            # 6 组面料与毛发物理预设
│   ├── geonodes.py                           # GPU Cloth/Hair Dynamics / Collider / Pin 节点组与时间轴引擎
│   ├── operators.py / world_operators.py     # Unified World 烘焙、Live Drape/3D 抓拽、快捷建景（含 Phase 3 演示）与 GPU 基准
│   ├── ui.py / world_ui.py                   # 统一 GPU XPBD 侧边栏面板
│   ├── i18n.py & locales/zh_hans.py          # 中英双语完整国际化字典
│   ├── core/                                 # world_binding, world_session, extractor, phase3_extractor, fluid_scene, hair_guides, diagnostics, realtime, pc2_io, mac_adapter
│   └── bin/                                  # gpu_xpbd_world.dll / libgpu_xpbd_world.dylib
└── tests/
    ├── test_world_phase0.py                  # RHI、Slang 跨后端等价、热核覆盖、动态池、BinaryArchive 与 Validation
    ├── test_world_phase1a_cloth_hair.py      # Cloth/Hair 完整物理套件（CUDA/Metal + Vulkan）
    ├── test_world_phase1b_fluid_rigid.py     # PBF 液体 + 动态 BVH + 5 力场 + 24 刚体 SDF + 320k 扩容
    ├── test_world_phase2a_coupling.py        # 瀑布湿布/长发漂浮/吊床兜球/风帆拉船 + 550k 极限混合压测
    ├── test_world_phase3_soft_body.py        # Tet Neo-Hookean FEM（斜四面体有限差分对拍、翻转恢复、体积守恒、BVH/风场）
    ├── test_world_phase3_rigid_joint.py      # 6 类 6-DOF 刚体关节、限位/马达、跨位图边界 33 路同步断裂与级联注销
    ├── test_world_phase3_cloth_hair.py       # 布料拉伸/折痕塑性、定量撕裂与非尾部重定位分裂、Cosserat 螺旋扭转回弹
    ├── test_blender53_hair_guide_proxy.py    # Blender 5.3 毛发向导代理 Schema 11 专项验证（弧长/xpbd_bind_u、脊线平滑、宽基线根参考、外部向导与旧缓存兼容）
    └── test_blender53_unified_world_e2e.py   # 7 阶段 Blender 5.3 Headless 全链路 E2E（含 Stage 7 Phase 3 验收）
```

---

## 构建、安装与测试

```bash
# 1. 构建并打包 Blender 5.3 扩展包（首次运行将自动拉取缓存 slangc；离线加 --offline）
python build.py --package

# 2. 安装到 Blender 5.3（Windows 示例）
blender --command extension install-file -r user_default -e "dist/gpu_xpbd_world-1.0.6-windows_x64.zip"

# 3. 运行全部 9 套自动化测试（Windows 自动测 CUDA + Vulkan；macOS 自动测 Metal + MoltenVK）
python tests/test_world_phase0.py
python tests/test_world_phase1a_cloth_hair.py
python tests/test_world_phase1b_fluid_rigid.py
python tests/test_world_phase2a_coupling.py
python tests/test_world_phase3_soft_body.py
python tests/test_world_phase3_rigid_joint.py
python tests/test_world_phase3_cloth_hair.py
blender -b --factory-startup --python-exit-code 1 --python tests/test_blender53_hair_guide_proxy.py
blender -b --factory-startup --python-exit-code 1 --python tests/test_blender53_unified_world_e2e.py
```

---

## 开源协议 / License

本项目采用 **[Apache License 2.0](LICENSE)** 开源发布。
