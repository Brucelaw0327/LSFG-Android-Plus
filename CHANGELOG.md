# 更新日志 / Changelog

## v0.2.1 — ColorOS 高刷半频修复（2026-12-26）

### 核心修复 / Core fix
- **修复 ColorOS Android 17 会话中 165 → 82.5 Hz 渲染半频**：移除悬浮窗的 `Surface.setFrameRate` 投票。SurfaceFlinger 的内容帧率调度器会把 165 Hz 投票按 `ExactOrMultiple` 解析，并以 82.5 Hz（165/2）渲染速率满足它，同时保持 165 Hz vsync，导致 HUD 显示 83 且刷新率在 165 与 82.5 之间周期性振荡。移除投票后不再触发该半频路径，帧率跟随系统峰值高刷档位。
- **HUD 显示当前刷新率、pacer 跟随当前 vsync**：移除此前为规避半频而加入的「峰值优先 / `165/83` 附标」与固定 pacer 周期逻辑，恢复实时显示与实际 vsync 对齐。

### 安装 / Install
- 签名与 v0.2.0 一致，可直接覆盖安装；需 Android 14+、Vulkan 1.1、仅 arm64-v8a。
- 仍需自行从 Steam 正版 Lossless Scaling 获取 `lsfg-vk.dll`（测试分支）。

---

## v0.2.1 — ColorOS high-refresh halving fix (2026-12-26)

### Core fix
- **Fixed ColorOS Android 17 165 → 82.5 Hz render-rate halving during sessions**: removed the overlay's `Surface.setFrameRate` vote. SurfaceFlinger's `SCHEDULER_CONTENT` resolved a 165 Hz vote as `ExactOrMultiple` and satisfied it with an 82.5 Hz (165/2) render rate while keeping 165 Hz vsync, making the HUD show 83 and oscillating between 165 and 82.5 Hz. Without the vote the halving path is no longer triggered; refresh rate follows the system peak mode.
- **HUD shows the current refresh rate and the pacer follows the live vsync**: removed the earlier peak-first / `165/83` HUD label and pinned pacer period workaround.

### Install
- Same signing key as v0.2.0, safe to install over the previous version; Android 14+, Vulkan 1.1, arm64-v8a only.
- `lsfg-vk.dll` still must be obtained from your own Steam copy of Lossless Scaling (beta branch).

---

## v0.2.0 — 纯 LSFG 4.0 / Rust 原生重写（2026-12-25）

### 核心变更 / Core changes
- **全面迁移 LSFG 4.0**：原生实现由 C++ 改为 Rust（11 个 crate），使用 4.0 SPIR-V 着色器管线；修复管线阶段屏障丢失导致的局部黑块闪烁。
- **稳定性修复**：缓存并复用非持久化 trans command buffer，修复长时间运行（约 7–8 分钟）后的 SIGSEGV 崩溃；AHB 拷贝改由外部信号量 fd 交接，缓存 Vulkan 过程地址。
- **自动刷新率**：自动识别当前屏幕刷新率（8 帧中位数 + ±3% 吸附到支持档位），HUD 显示当前屏幕 Hz；移除手动 VSync 对齐、刷新率覆盖与松弛滑块。
- **节奏精简**：仅保留「低延迟」与「自定义」（EMA / 离群阈值 / 队列深度）；移除平滑、均衡预设、FPS 上限、抗伪影与 HDR 相关逻辑。默认光流缩放 `0.45`，原始帧率超阈值自动关闭阈值 `66`。
- **性能与响应**：1Hz `dumpsys` 探测移出主线程，修复周期性 1 秒卡顿；移除常驻 120Hz Choreographer 刷新；持久化 `VkPipelineCache` 加快启动与旋转恢复；捕获去重改为 32×18 RGB 网格，新增原始采集计数与 1Hz FPS 遥测。

### DLL 与文案 / DLL and copy
- 需使用 Steam 正版 Lossless Scaling **`lsfg-vk` 测试分支**中的 `lsfg-vk.dll`（默认公开分支不含此文件）；保留文件名校验，不做 SHA256 白名单，官方更新可直接用。
- 法律声明、选 DLL 提示与教程文案同步更新；移除抽屉警告弹窗与教程警告。

### 交互与无障碍 / UX and accessibility
- 悬浮球与抽屉入口统一改为固定独立句柄窗口，修复抽屉图标在左右边缘跳变。
- 无障碍前台探测过滤 ColorOS 游戏助手等辅助浮层包名，修复「刷新当前应用」误显示游戏助手及由此触发的会话自动停止。
- MediaProjection 模式下在主页明确提示「刷新当前应用」需开启无障碍服务。

### 构建 / Build
- Release 使用正式签名、R8 混淆、ThinLTO，并包含 native 符号表；仅 `arm64-v8a`。

### 安装与已知限制 / Install and known limits
- Android 14+（minSdk 34）、Vulkan 1.1、仅 arm64-v8a；**与旧版签名不同，升级需先卸载旧版**。
- 应用不分发 `lsfg-vk.dll`，请从自己已购买的 Steam 副本获取。
- 不支持 HDR；MediaProjection 模式无特权前台探测，自动悬浮层刷新当前应用依赖无障碍；原始帧率超阈值自动关闭仅对 Shizuku/Root 生效。

---

## v0.2.0 — Pure LSFG 4.0 / Rust native rewrite

### Core changes
- **Migrated to LSFG 4.0**: replaced the C++ native implementation with Rust (11 crates) using the 4.0 SPIR-V pipeline; fixed dropped stage barriers that caused random black tile flicker.
- **Stability**: cached and reused non-persistent trans command buffers, fixing the SIGSEGV after ~7–8 minutes of runtime; AHB copy now handed off via external semaphore fd, Vulkan proc addresses cached.
- **Automatic refresh rate**: detects the live display refresh rate (8-frame median, ±3% snap to supported modes), shows screen Hz in the HUD; removed manual VSync alignment, refresh-rate override and slack slider.
- **Simplified pacing**: kept only Low Latency and Custom (EMA / outlier ratio / queue depth); removed Smooth, Balanced, FPS cap, anti-artifacts and HDR logic. Default flow scale `0.45`, original-FPS guard threshold `66`.
- **Performance**: moved the 1Hz `dumpsys` probe off the main thread, fixing the periodic 1-second stutter; removed the unconditional 120Hz Choreographer invalidate loop; persisted `VkPipelineCache` for faster startup and rotation recovery; capture dedup now uses a 32×18 RGB grid, with raw capture counter and 1Hz FPS telemetry.

### DLL and copy
- Requires `lsfg-vk.dll` from the **`lsfg-vk` beta branch** of a legitimately owned Steam copy of Lossless Scaling (not included in the default public branch). Filename check retained; no SHA256 whitelist, so official DLL updates work.
- Legal notice, DLL picker hints and tutorial copy updated; drawer warning dialog and tutorial warning removed.

### UX and accessibility
- Floating dot and drawer entries now use the same fixed independent handle window, fixing the drawer handle jumping between screen edges.
- Accessibility foreground probe filters auxiliary overlay packages such as the ColorOS game assistant, fixing both the incorrect "Refresh current app" result and the resulting false session auto-stop.
- Home screen now notes that refreshing the current app under MediaProjection requires the accessibility service.

### Build
- Release uses proper signing, R8, ThinLTO and includes native symbol tables; `arm64-v8a` only.

### Install and known limits
- Android 14+ (minSdk 34), Vulkan 1.1, arm64-v8a only. **Signed with a new key — uninstall the previous version before installing.**
- The app does not distribute `lsfg-vk.dll`; obtain it from your own Steam copy.
- No HDR support; no privileged foreground watcher under MediaProjection (refreshing the current app requires accessibility); original-FPS guard only applies to Shizuku/Root capture.
