# 第4章: Isaac Lab による Unitree Go2 強化学習の実行とポリシー書き出し

この章では、第3章で設計した報酬関数・コマンド拡張・MDP 設定を **Isaac Lab（v3.0.0-EA）** 上で実際に動かし、Unitree Go2 の平坦環境歩行・旋回ポリシーを学習させます。さらに、学習中の TensorBoard / ログから学習曲線・報酬内訳を可視化し、次章の Isaac Sim 単体実行に必要な **TorchScript（`policy.pt`）・ONNX（`policy.onnx`）・環境設定バンドル（`env.yaml`, `IO_descriptors.yaml`）** を書き出します。

---

## 1. この章のファイル構成

```text
04_isaac_lab_go2_training/
├── README.md
├── images/
│   ├── training_curves.png      # 学習報酬・エピソード長・成功率・追従誤差の推移（実測）
│   ├── reward_breakdown.png     # 各報酬項の収束曲線（実測）
│   └── go2_training_eval.png    # play_go2_flat.sh 実行時の評価スナップショット（実測）
└── scripts/
    ├── go2_nav_commands.py      # その場旋回 15% + 完全停止 10% を含む NavVelocityCommand
    ├── go2_nav_env_cfg.py       # UnitreeGo2FlatNavEnvCfg（Gymnasium タスク登録を含む）
    ├── train_go2_flat.sh        # 4,096 並列・1,000 iter ヘッドレス学習ランチャー
    ├── play_go2_flat.sh         # 評価動画レンダリング & TorchScript/ONNX 書き出しランチャー
    └── plot_training_curves.py  # TensorBoard イベントファイルから学習グラフを生成
```

---

## 2. Isaac Lab 環境設定と拡張ポイントのコード解説

### 2.1 `go2_nav_commands.py`: Nav2 向けの速度コマンド拡張
Isaac Lab の `UniformVelocityCommand` は並進 $(v_x, v_y)$ と角速度 $\omega_z$ を独立に一様サンプリングするため、「ロボットが止まったまま首を振る／その場で向きを変える（$v_x = 0, v_y = 0, |\omega_z| > 0.25$）」ケースがほとんど学習されません。

`go2_nav_commands.py` では `make_nav_velocity_command()` によって `pxr` / `isaaclab` モジュールを **SimulationApp 起動後に遅延ロード** しつつ、`NavVelocityCommand` で以下の 3 種類の環境を毎リサンプリング時（`resampling_time_range = (4.0, 7.0)` 秒）に割り当てます：

- **10% (`rel_standing_envs = 0.10`)**: 完全停止指令 $(0, 0, 0)$
- **15% (`rel_turn_in_place_envs = 0.15`)**: その場旋回指令 $(0, 0, \omega_z^*)$（$|\omega_z^*| \ge 0.25\text{ rad/s}$）
- **75%**: 歩行＋旋回指令 $(v_x^* \in [-0.6, 1.0],\; v_y^* \in [-0.4, 0.4],\; \omega_z^* \in [-1.0, 1.0])$
- **`heading_command = False`**: Nav2 からの指令と同じく直接角速度 $\omega_z^*$ に追従するモード

### 2.2 `go2_nav_env_cfg.py`: 報酬と直立姿勢のカスタマイズ
標準の `UnitreeGo2FlatEnvCfg` を継承した `UnitreeGo2FlatNavEnvCfg` と `UnitreeGo2FlatNavPPORunnerCfg`（`max_iterations = 1000`）は、起動時に Gymnasium へカスタムタスク ID **`Isaac-Velocity-Flat-Unitree-Go2-Nav-v0`** として登録されます。

主な変更箇所（第3章で述べた工学的根拠に対応）：
- **`nav_feet_air_time`**: 通常は並進速度のみをゲート条件にしますが、`||v_xy|| > 0.1` **または** `|omega_z| > 0.1` の場合に滞空時間報酬（`weight = 0.25, threshold = 0.25`）を与えることで、その場旋回でも自然に足を浮かせて回転します。
- **`base_height_l2`**: `target_height = 0.30`、`weight = -3.0` に設定し、腹ばい歩行を防止しつつ膝を過度に伸ばし切る硬直姿勢を避けます。
- **`undesired_contacts`**: 太ももリンク（`.*_thigh`）への接地に `-1.0` のペナルティを付与します。
- **`stand_still`**: 静止指令時の関節移動を `-0.20` で抑制します。

---

## 3. 学習の実行手順 (`train_go2_flat.sh`)

Isaac Lab のソースツリー（本環境では `/tmp/IsaacLab`）と Mamba 環境 `isaac` を使用し、以下のコマンドで学習を実行します。

```bash
export ISAACLAB_PATH=/tmp/IsaacLab
bash 04_isaac_lab_go2_training/scripts/train_go2_flat.sh
```

スクリプト内部では、本リポジトリの `scripts/` を `PYTHONPATH` に追加した上で、`go2_nav_env_cfg` をインポートしてから Isaac Lab の `rsl_rl/train.py` を呼び出します：
- タスク名: `Isaac-Velocity-Flat-Unitree-Go2-Nav-v0`
- 最大イテレーション: `MAX_ITERS="${MAX_ITERS:-1000}"`（並列環境数 4,096、`--headless`）

### 3.1 実測された学習結果（1,000 Iteration 完了ログ）
NVIDIA RTX PRO 6000 Blackwell 環境での実際の 1,000 イテレーション学習ラン（`/tmp/IsaacLab/logs/rsl_rl/unitree_go2_flat_nav/2026-12-11_05-01-18`）において、以下の通りわずか **5 分 40 秒** で 9,830 万ステップを完走し、高安定ポリシーが収束しました。

| 実測指標 | 値 | 解釈 |
|---|---|---|
| **Training time** | **`340.01 seconds`**（約 5.7 分） | 4,096 並列 GPU 物理シミュレーションによる高速学習 |
| **Total steps** | **`98,304,000` ステップ** | 約 1 億ステップ相当の歩行・旋回経験を蓄積 |
| **Mean reward** | **`39.67`** | 安定した高い総報酬へ収束 |
| **Mean episode length** | **`997.51` / 1000** | ほぼ全エピソードが最大長（20 秒）まで転倒せずに完走 |
| **Metrics/success_rate** | **`1.0000`** | 全環境でナビゲーション追従タスク成功 |
| **Episode_Termination/time_out** | **`0.9864`**（98.64%） | 終了理由の 98.6% がタイムアウト完走（`base_contact` 転倒は僅か `0.0136`） |
| **error_vel_xy / error_vel_yaw** | **`0.0810 m/s`** / **`0.1150 rad/s`** | 並進・旋回ともに高精度な指令追従 |
| **base_height_l2 / undesired_contacts** | **`-0.0043`** / **`-0.0000`** | 目標高さ `0.30 m` 付近を保ちつつ、太もも接地ゼロを達成 |
| **stand_still** | **`-0.0200`** | 停止指令時の不要な足踏みを最小限に抑制 |

---

## 4. 学習曲線・報酬内訳の可視化

学習完了後、グラフ生成スクリプトを実行して収束挙動を確認します。

```bash
/home/kuzuhara/miniforge3/envs/isaac/bin/python \
  04_isaac_lab_go2_training/scripts/plot_training_curves.py
```

### 4.1 学習曲線 (`training_curves.png`)
![Go2 学習曲線](images/training_curves.png)

- **平均報酬・エピソード長**: イテレーション 200 付近までに一気に立ち上がり、最終的にエピソード長 **997.5 / 1000** で安定していることが分かります。
- **追従誤差**: 並進誤差 `error_vel_xy`・旋回誤差 `error_vel_yaw` ともに滑らかに単調減少し、指令値に対して高い追従性を獲得しています。

### 4.2 報酬項別の内訳推移 (`reward_breakdown.png`)
![Go2 報酬内訳推移](images/reward_breakdown.png)

- `track_lin_vel_xy_exp` と `track_ang_vel_z_exp` が安定して高水準を維持する一方、`base_height_l2`（目標 $z = 0.30\text{ m}$）と `undesired_contacts`（太もも接触）のペナルティが **ほぼゼロ（`-0.0043` / `0.0000`）へ収束** しており、腹ばいにならず自然な姿勢で歩けていることが数値的にも裏付けられます。

---

## 5. ポリシー評価と TorchScript / ONNX エクスポート (`play_go2_flat.sh`)

学習したモデルをチェックポイントから読み込み、評価動画の記録と第5章用のポリシーバンドル書き出しを行います。

```bash
export ISAACLAB_PATH=/tmp/IsaacLab
bash 04_isaac_lab_go2_training/scripts/play_go2_flat.sh --video --video_length 200
```

このスクリプトを実行すると、Isaac Lab 標準の `rsl_rl/play.py` が：
1. `--headless --enable_cameras --video` で評価ロールアウト動画（`clip_model_999_0000.mp4`）をレンダリングし、
2. チェックポイントの `exported/` ディレクトリへ **推論用ファイル一式** を自動出力します。

![Isaac Lab 評価動画のワンシーン](images/go2_training_eval.png)

出力された以下の 5 ファイルを第5章の `05_isaac_sim_policy_deployment/models/` に配置し、次の Isaac Sim 単体実行へ渡します：

- `policy.pt`（TorchScript 形式のニューラルネット）
- `policy.onnx` / `policy.onnx.data`（ONNX Runtime 互換モデル）
- `env.yaml`（関節名・PD ゲイン・`action_scale`・`default_joint_pos`・観測定義）
- `IO_descriptors.yaml`（入力 48 次元・出力 12 次元の入出力スキーマ）

---

## 6. 次章へのつながり

ここまでで、**「自然な高さ（0.30 m 目標）で歩行・旋回・停止をこなす Go2 ポリシー」** の学習と書き出しが完了しました。次の **[第5章: Isaac Sim 6.1 へのポリシー導入と歩行・旋回検証](../05_isaac_sim_policy_deployment/README.md)** では、Isaac Lab を使わずに純粋な Isaac Sim 6.1 スタンドアロン環境へこのポリシーを読み込み、速度追従性能と最低胴体高さを実測検証します。
