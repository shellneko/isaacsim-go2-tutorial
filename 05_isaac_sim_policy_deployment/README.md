# 第5章: Isaac Sim 6.1 へのポリシー導入と単独歩行・旋回検証

前章で Isaac Lab を使って学習・エクスポートしたポリシーを、この章では **Isaac Lab に依存しない純粋な Isaac Sim 6.1（Python API）** 環境に導入します。ここで動作を確認しておくことで、次章以降で独自のアリーナや RGB-D カメラ・360° RTX LiDAR・ROS 2 ブリッジを自由に追加できるようになります。

---

## 1. この章のファイル構成

```text
05_isaac_sim_policy_deployment/
├── README.md
├── images/
│   ├── go2_policy_walk.png      # Phase 2 直進歩行中の Isaac Sim レンダリング（実測）
│   ├── go2_policy_turn.png      # Phase 3 左旋回中の Isaac Sim レンダリング（実測）
│   └── velocity_tracking.png    # 5段階指令に対する実測速度・Yawレート・胴体高さグラフ
├── models/
│   ├── policy.pt                # TorchScript ポリシー本体
│   ├── policy.onnx              # ONNX ポリシー
│   ├── policy.onnx.data
│   ├── env.yaml                 # Isaac Lab から書き出された環境・関節・ゲイン定義
│   └── IO_descriptors.yaml      # 入出力記述子
└── scripts/
    └── run_go2_policy.py        # RobotPolicyRunner による 5 フェーズ検証スクリプト
```

---

## 2. Isaac Sim 6.1 の `RobotPolicyRunner` の仕組み

Isaac Sim 6.1 に付属する `isaacsim.robot.policy.examples.runtime` パッケージは、Isaac Lab が書き出す **ポリシーバンドル（`policy.pt` + `env.yaml` + `IO_descriptors.yaml`）** をそのまま読み込んでロボットを制御するための公式ランタイムを提供しています。

### 2.1 バンドルに含まれる主要クラス
- **`PolicyArtifact.from_bundle(models_dir, backend="torchscript", model_sha256=...)`**:  
  `models/` フォルダの `env.yaml` と `policy.pt` を読み込み、モデルのハッシュ整合性をチェックした上で、物理エンジン側の関節順序とポリシーが学習した関節順序・PD ゲイン（$K_p, K_d$）・`default_joint_pos` を自動マッピングします。
- **`PolicySpec`**:  
  使用する USD アセット（`${assets_root}/Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd`）、物理エンジン（`"physx"`）、および初期姿勢（`default_spawn_orientation=(1.0, 0.0, 0.0, 0.0)`）を指定します。
- **`RobotPolicyRunner`**:  
  指定した USD パス `/World/Go2` にロボットをスポーンし、物理コールバック `runner.step(step_size, cmd)` を呼ぶたびに以下を自動実行します：
  1. 48 次元の観測ベクトル $o_t$ を現在の関節状態・ベース姿勢・速度指令 `[vx, vy, wz]` から組み立てる
  2. ポリシーを推論（50 Hz / decimation = 4）して 12 次元の行動 $a_t$ を得る
  3. 目標関節角度 $q_{\text{target}} = q_{\text{default}} + \alpha \cdot a_t$ を内部 PD コントローラへ適用する

### 2.2 重要な実装ポイント（Sim-to-Sim 安定化の 3 要素）
スタンドアロン Isaac Sim で学習時と同じ性能を引き出すために、`run_go2_policy.py` では以下の 3 点を丁寧に揃えています。

1. **物理ステップ周期と描画・制御周期の一致**:
   - `physics_dt = 0.005` s（**200 Hz**）
   - `decimation = 4` $\rightarrow$ `rendering_dt = 0.02` s（**50 Hz**）
   - `SimulationManager.register_callback(on_physics_step, IsaacEvents.POST_PHYSICS_STEP)` に登録することで、1 回の `world.step(render=True)` の間に 4 回の物理更新＋ポリシー制御が正確に走ります。
2. **地面摩擦係数の再現（静止・動摩擦 `1.0` / 反発 `0.0`）**:
   - 学習環境（Isaac Lab デフォルト地面摩擦 `1.0`）と一致させるため、USD 上の `/World/ground/GroundPlane/CollisionPlane` に `UsdPhysics.MaterialAPI` で静摩擦 `1.0`・動摩擦 `1.0`・反発係数 `0.0` を設定します。これがデフォルト値（0.5 程度）のままだと、急旋回時に足が滑って追従性が落ちます。
3. **司令速度の加速度リミッタ（Acceleration Limiter）**:
   - テストプログラムや後の Nav2 がステップ関数（瞬間的な 0 $\rightarrow$ 0.55 m/s、またはブレーキ時の +0.55 $\rightarrow$ 0）を送ると、ロボットが大きく前傾して躓く原因になります。
   - そのため、毎ステップ目標コマンドを `max_accel = [1.5 m/s², 1.2 m/s², 2.0 rad/s²]` で滑らかにランプ追従させてから `runner.step()` へ渡します。

---

## 3. 実行方法と 5 フェーズ歩行・旋回テスト

以下のコマンドを実行すると、ヘッドレスモードで 5 段階の速度指令テストを実行し、画像 2 枚（歩行・旋回）と速度追従グラフ 1 枚を `images/` に出力します。

```bash
OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y \
  /home/kuzuhara/miniforge3/envs/isaac/bin/python \
  05_isaac_sim_policy_deployment/scripts/run_go2_policy.py --headless
```
> GUI ウィンドウで見たい場合は `--headless` を外して実行してください。

### テストスケジュール（全 16 秒 / 5 フェーズ）

| フェーズ | 時間帯 | 指令値 `[vx, vy, wz]` | 確認内容 |
|---|---|---|---|
| **Phase 1: Stand** | `0.0 - 2.0 s` | `[0.0, 0.0, 0.0]` | スポーン着地と静止時の直立安定性 |
| **Phase 2: Walk** | `2.0 - 6.0 s` | `[0.55, 0.0, 0.0]` | 前進直進歩行の速度立ち上がりと姿勢 |
| **Phase 3: Turn Left** | `6.0 - 10.0 s` | `[0.35, 0.0, +0.65]` | 前進しながらの左旋回 |
| **Phase 4: Turn Right** | `10.0 - 14.0 s` | `[0.35, 0.0, -0.65]` | 逆向き（右旋回）への滑らかな切り返し |
| **Phase 5: Stop** | `14.0 - 16.0 s` | `[0.0, 0.0, 0.0]` | 減速ブレーキと停止時の静止維持 |

---

## 4. 実測結果とレンダリング画像

### 4.1 コンソール出力（実測値）
実際の `--headless` 実行ではエラーゼロで完了し、以下の数値が得られました。

- **最終到達位置**: `Final Go2 position: [3.164, 0.804, 0.329]`
- **全区間を通じた最低胴体高さ**: **`Minimum base height z during run: 0.317 m`**（一度も腹ばい・膝折れせず、`0.317〜0.34 m` の理想的な直立高さを維持！）

### 4.2 前進・旋回シーンのレンダリング画像
| Phase 2: 直進歩行 (`go2_policy_walk.png`) | Phase 3: 左旋回 (`go2_policy_turn.png`) |
|---|---|
| ![直進歩行シーン](images/go2_policy_walk.png) | ![左旋回シーン](images/go2_policy_turn.png) |

### 4.3 速度追従性と胴体高さの時系列グラフ (`velocity_tracking.png`)
![速度追従性と胴体高さのグラフ](images/velocity_tracking.png)

このグラフから以下の 3 点が確認できます：
1. **上段（並進速度 $v_x$）**: 加速度リミッタを通した目標指令（破線）に対し、実測速度（実線）が `0 -> 0.55 -> 0.35 -> 0.0 m/s` を高い精度で追従し、Phase 5 の停止ブレーキでも転倒せずゼロへ減速しています。
2. **中段（角速度 $\omega_z$）**: 左旋回 `+0.65 rad/s` から右旋回 `-0.65 rad/s` への符号反転を含む急な旋回切り返しにも遅れなく追従しています。
3. **下段（胴体高さ $z$ とロール・ピッチ角）**: 停止・直進・左右旋回の全期間にわたって胴体高さが **`0.317 m` 以上** に保たれ、ロール・ピッチ角の揺れも非常に小さく抑えられています。

---

## 5. 次章へのつながり

これで、**Isaac Sim 6.1 上で思い通りの速度指令 $(v_x, v_y, \omega_z)$ に従って安定に歩き・曲がり・止まれる Unitree Go2** が完成しました。次の **[第6章: コードによる RGB-D カメラ・LiDAR マウントと ROS 2 ブリッジ](../06_code_based_sensors_and_ros2_bridge/README.md)** では、GUI を使わずに Python コードのみで Go2 の胴体に **RGB-D カメラ** と **360° RTX LiDAR** を取り付け、ROS 2 Jazzy トピックとして配信します。
