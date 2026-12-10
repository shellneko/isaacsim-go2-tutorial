# 第3章: 強化学習 (PPO) と Unitree Go2 報酬・姿勢設計の完全理解

この章では、次の第4章で Isaac Lab を使って **Unitree Go2 に「安定した姿勢で歩行・旋回・停止を行うポリシー」を学習させる** 前に、強化学習アルゴリズム **PPO（Proximal Policy Optimization）** の数学的仕組み、4足歩行ロボットの観測・行動・アクチュエータ（PD 制御）構造、そして本チュートリアルで実際に設計・検証した **報酬設計（Reward Engineering）の勘所と失敗事例からの改善プロセス** を、基礎から技術的詳細まで徹底的に解説します。

---

## 1. 全体概念図: Go2 の強化学習ループと 12 関節構造

![Unitree Go2 の強化学習ループと 12 関節構造](images/go2_rl_loop_and_joints.png)

Unitree Go2 は各脚に 3 つの関節（合計 **12 自由度 / 12 DOF**）を持つ四足歩行ロボットです。

| 脚の名称 | USD / Isaac Lab 関節構成 | 各脚の 3 関節 |
|---|---|---|
| **FL** (Front Left: 左前脚) | `FL_hip_joint`, `FL_thigh_joint`, `FL_calf_joint` | **Hip（股関節・横ロール）**: 開脚・内閉 |
| **FR** (Front Right: 右前脚) | `FR_hip_joint`, `FR_thigh_joint`, `FR_calf_joint` | **Thigh（太もも・ピッチ）**: 脚の前後振り |
| **RL** (Rear Left: 左後脚) | `RL_hip_joint`, `RL_thigh_joint`, `RL_calf_joint` | **Calf（すね・膝ピッチ）**: 脚の屈伸・地面蹴り |
| **RR** (Rear Right: 右後脚) | `RR_hip_joint`, `RR_thigh_joint`, `RR_calf_joint` | — |

物理シミュレータ（PhysX GPU / Isaac Lab）内部では **200 Hz（$\Delta t_{\text{physics}} = 0.005\text{ s}$）** で剛体力学と地面接触計算が進み、**decimation = 4** によって **50 Hz（$\Delta t_{\text{policy}} = 0.02\text{ s}$）** ごとにニューラルネットワーク（方策 / Policy）が次の目標関節角度を出力します。

---

## 2. 初心者向け解説: 強化学習と MDP（マルコフ決定過程）

強化学習（Reinforcement Learning: RL）は、**「正解の関節角度データを人間が 1 フレームずつ教える」のではなく、「目標（前に進む・転ばない・省エネ）に対する点数（報酬）だけを定義し、ロボット自身が何億ステップもの試行錯誤で動きを発見する」** 学習手法です。

数学的には **マルコフ決定過程（MDP: Markov Decision Process）** $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ として定式化されます。

| 記号 | 名称 | 本チュートリアルの Go2 での意味 |
|---|---|---|
| $s_t \in \mathcal{S}$ | 状態 / 観測 ($o_t$) | 胴体の速度・角速度、重力方向ベクトル、目標速度指令 $(v_x^*, v_y^*, \omega_z^*)$、12 関節の角度・角速度、前回の行動（計 **48 次元**） |
| $a_t \in \mathcal{A}$ | 行動 (Action) | 12 関節に対する目標角度オフセット $\Delta q_t \in \mathbb{R}^{12}$ |
| $P(s_{t+1} \mid s_t, a_t)$ | 状態遷移確率 | PhysX による Go2 の剛体物理演算と地面摩擦・反力 |
| $r_t = R(s_t, a_t)$ | 即時報酬 (Reward) | 「指令通りに歩けたか」「姿勢を保てているか」「転倒していないか」を毎ステップ加算したスコア |
| $\gamma \in (0, 1)$ | 割引率 | 将来の報酬を現在どれだけ重視するか（典型値 $\gamma = 0.99$） |

ロボット（エージェント）は時刻 $t$ ごとに割引累積報酬（Return）の期待値 $J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{\infty} \gamma^t r_t\right]$ を最大化するように、方策 $\pi_\theta(a_t \mid o_t)$ の重み $\theta$ を更新します。

---

## 3. PPO（Proximal Policy Optimization）の仕組み

Go2 の並列強化学習には、連続値制御で事実上の標準となっている **Actor-Critic 型の PPO**（RSL-RL 実装）を使用します。

### 3.1 Actor と Critic の役割分担
1. **Actor（方策ネットワーク $\pi_\theta(a_t \mid o_t)$）**:
   現在の観測 $o_t \in \mathbb{R}^{48}$ を受け取り、行動のガウス分布の平均 $\mu_\theta(o_t) \in \mathbb{R}^{12}$ と標準偏差 $\sigma_\theta$ を出力します。推論・デプロイ時（第5章以降）にはこの Actor の平均 $\mu_\theta(o_t)$ のみを取り出して決定論的に動かします。
2. **Critic（価値ネットワーク $V_\phi(o_t)$）**:
   現在の状態から今後どれだけ累積報酬を得られそうか（状態価値 $V(s_t)$）を予測します。学習中のみ使われ、行動の良し悪しを評価する基準線（ベースライン）になります。

### 3.2 GAE（Generalized Advantage Estimation）によるアドバンテージ推定
「ある行動 $a_t$ が、普段の平均的な期待値よりどれだけ良かったか（＝アドバンテージ $\hat{A}_t$）」を低分散・低バイアスで計算するため、**GAE** を用います。

まず時刻 $t$ の TD 誤差（1 ステップ先の現実と予測のギャップ）を次式で求めます：

$$\delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$$

これを将来の時刻へ係数 $(\gamma \lambda)^l$ で減衰加算したものが GAE アドバンテージです（$\lambda \in [0, 1]$ は典型値 $0.95$）：

$$\hat{A}_t = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}$$

$\hat{A}_t > 0$ なら「思ったより良い結果になった行動なので確率を上げる」、$\hat{A}_t < 0$ なら「思ったより悪い行動なので確率を下げる」方向へ更新します。

### 3.3 Clipped Surrogate Objective（PPO の核心）
通常の方策勾配法で一度に重み $\theta$ を大きく更新しすぎると、ポリシーが突然崩壊してロボットが歩けなくなります。PPO では更新前の方策 $\pi_{\theta_{\text{old}}}$ と新方策 $\pi_\theta$ の確率比 $r_t(\theta)$ を定義し、更新幅を $[1 - \epsilon, 1 + \epsilon]$（典型値 $\epsilon = 0.2$）にクリップします：

$$r_t(\theta) = \frac{\pi_\theta(a_t \mid o_t)}{\pi_{\theta_{\text{old}}}(a_t \mid o_t)}$$

$$L^{\text{CLIP}}(\theta) = \mathbb{E}_t \left[ \min \left( r_t(\theta) \hat{A}_t, \; \text{clip}\big(r_t(\theta), 1 - \epsilon, 1 + \epsilon\big) \hat{A}_t \right) \right]$$

さらに Critic の誤差 $L^{\text{VF}}(\phi) = \frac{1}{2}(V_\phi(s_t) - \hat{R}_t)^2$ と探索を促すエントロピー正則化 $H(\pi_\theta)$ を合わせ、数千並列環境から集めたバッチで安定して勾配更新を繰り返します。

---

## 4. Go2 の観測空間（48 次元）・行動空間・PD アクチュエータモデル

第4章で書き出す `env.yaml` と `IO_descriptors.yaml` に対応した、Go2 平坦環境ポリシーの入出力仕様は以下の通りです。

### 4.1 観測ベクトル $o_t \in \mathbb{R}^{48}$

| 順番 | 観測項目 | 次元数 | 座標系・説明 |
|---|---|---|---|
| 1 | `base_lin_vel` | 3 | 胴体ローカル座標系の並進速度 $(v_x, v_y, v_z)$ $[\text{m/s}]$ |
| 2 | `base_ang_vel` | 3 | 胴体ローカル座標系の角速度 $(\omega_x, \omega_y, \omega_z)$ $[\text{rad/s}]$ |
| 3 | `projected_gravity` | 3 | 胴体座標系から見た単位重力ベクトル $g_{\text{body}}$（直立水平時は $[0, 0, -1]$） |
| 4 | `velocity_commands` | 3 | 上位プランナやナビゲーションから与えられる目標指令 $(v_x^*, v_y^*, \omega_z^*)$ |
| 5 | `joint_pos_rel` | 12 | デフォルト立ち姿勢からの関節角度偏差 $q - q_{\text{default}}$ $[\text{rad}]$ |
| 6 | `joint_vel_rel` | 12 | 各関節の角速度 $\dot{q}$ $[\text{rad/s}]$ |
| 7 | `last_action` | 12 | 1 ステップ前（$20\text{ ms}$ 前）にポリシーが出力した行動 $a_{t-1}$ |
| **合計** | — | **48** | — |

> **ポイント（なぜ `projected_gravity` を使うのか？）**  
> ロボットがどこを向いていても「地面の真下方向」を胴体ローカル座標で 3 数値として渡すことで、絶対的なワールド座標や方位（Yaw）に依存しない **座標不変（どの部屋でも同じように歩ける）** ポリシーが獲得できます。

### 4.2 行動からモータートルクへの変換（PD 制御）
ポリシーが直接 12 個のトルク値を出力するのではなく、**デフォルト姿勢 $q_{\text{default}}$ からの目標角度オフセット** を出力し、内部で高速（200 Hz）な PD 制御器が関節トルクを計算します：

$$q_{\text{target}} = q_{\text{default}} + \alpha \cdot a_t \quad (\alpha = 0.25)$$

$$\tau = K_p \left( q_{\text{target}} - q \right) - K_d \dot{q}$$

**なぜ位置ターゲット＋PD 制御にするのか？**  
ばね・ダンパ系として物理的に安定した復元力を持たせることで、ニューラルネットのわずかなノイズでも関節が暴走せず、Sim-to-Real / Isaac Sim 単体デプロイ時のロバスト性が劇的に向上します。

---

## 5. ナビゲーション向け Go2 報酬関数（Reward Function）と工学的改善ストーリー

このチュートリアルで最も技術的価値が高いのが **「なぜ Nav2 と組み合わせる Go2 ポリシーに独自のカスタマイズが必要だったのか」** という点です。

### 5.1 Isaac Lab デフォルト設定で実際に起きた 2 つの落とし穴
本リポジトリ構築時の実測検証により、Isaac Lab 標準の `UnitreeGo2FlatEnvCfg` のまま学習・デプロイすると、自律ナビゲーション（第6〜7章）において致命的な問題が発生することが確認されました。

1. **落とし穴①: デフォルトでは「超低空腹ばい歩行（$z \approx 0.11\sim 0.15\text{ m}$）」を学習してしまう**
   - 標準平坦設定では `undesired_contacts = None` かつ高さ維持報酬 `base_height_l2` が設定されていません。
   - RL エージェントは「姿勢を高く保つ報酬がないなら、膝を大きく曲げて重心を下げた方が転倒しにくくエネルギー損失も減る」と学習してしまいます。
   - その結果、**頭頂部に取り付ける RGB-D カメラと 360° RTX LiDAR の高さが低くなりすぎ、歩行中に足や地形に遮蔽・振動する** 問題が生じます。

2. **落とし穴②: 目標高さ $0.34\text{ m}$ に重いペナルティ（`weight = -12..-15`）を掛けると「膝つっぱり・急減速転倒」になる**
   - `go2.usd` の `default_joint_pos` が自然に作る直立高さは第2章の実測で **`z ≈ 0.286 m`**（走行中は `0.30〜0.33 m`）です。
   - ところが `target_height = 0.34 m` を強い重みで強制すると、ポリシーは高さを稼ぐために **膝（calf）を棒のように真っ直ぐ伸ばし切った硬直姿勢** を学習してしまい、第5章の速度切替（前進 $\rightarrow$ 停止ブレーキ）時に衝撃を吸収できず転倒するリスクが上がります。

### 5.2 本チュートリアルで構築した報酬関数一覧と数式

第4章の `04_isaac_lab_go2_training/scripts/go2_nav_env_cfg.py`（クラス `UnitreeGo2FlatNavEnvCfg`）では、これらの知見を反映し、**「自然な直立高さ（`0.30 m`）」「静止時のピタッと止まる安定性」「その場旋回と並進＋旋回の両立」「Nav2 速度指令への滑らかな追従」** をバランス良く獲得する以下の報酬設計を採用しています。

| 報酬項名 | 重み $w_i$ | 数学的定式化 / 役割 |
|---|---|---|
| `track_lin_vel_xy_exp` | **`+1.5`** | $w \cdot \exp\left(-\frac{\|(v_x, v_y) - (v_x^*, v_y^*)\|^2}{\sigma^2}\right)$（水平並進速度指令への追従，$\sigma^2 = 0.25$） |
| `track_ang_vel_z_exp` | **`+1.0`** | $w \cdot \exp\left(-\frac{(\omega_z - \omega_z^*)^2}{\sigma^2}\right)$（Yaw 旋回速度指令への追従，$\sigma^2 = 0.25$） |
| `feet_air_time` (`nav_feet_air_time`) | **`+0.25`** | 速度指令あり（$\|v^*_{xy}\| > 0.1$ **または** $|\omega_z^*| > 0.1$）のとき、滞空時間 $t_{\text{air}} - 0.25\text{ s}$ を報酬化。**静止時のみオフ**にし、その場旋回でも確実に足踏みさせる独自拡張！ |
| `base_height_l2` | **`-3.0`** | $w \cdot (z_{\text{base}} - 0.30)^2$。自然な $0.30\text{ m}$ を緩やかに保ち、腹ばいも棒立ち硬直も防ぐ |
| `undesired_contacts` | **`-1.0`** | `.*_thigh`（太もも）に $1.0\text{ N}$ 以上の接地が起きた場合にペナルティ |
| `stand_still` | **`-0.20`** | 指令がゼロ（$\|v^*\| < 0.05$）のときに関節がデフォルト姿勢から動くとペナルティ。停止時の足踏み暴走を抑制 |
| `joint_deviation_l1` | **`-0.05`** | $w \cdot \sum |q_j - q_{j,\text{default}}|$。不要に不自然な開脚・ねじれ姿勢を抑制 |
| `feet_slide` | **`-0.05`** | 接地中の足先水平速度にペナルティを与え、引きずり・スリップ歩行を防ぐ |
| `lin_vel_z_l2` | **`-2.0`** | 胴体の上下バウンス $\dot{z}^2$ を抑制（カメラ・LiDAR ブレ低減に直結） |
| `ang_vel_xy_l2` | **`-0.05`** | 胴体のロール・ピッチ振動 $\omega_x^2 + \omega_y^2$ を抑制 |
| `flat_orientation_l2` | **`-2.5`** | 胴体の傾き（$g_{xy}^2$）を抑制し水平を保つ（LiDAR の 2D スキャン面を水平に維持！） |
| `dof_torques_l2` / `dof_acc_l2` / `action_rate_l2` | `-2e-4` / `-2.5e-7` / `-0.01` | 省エネ・滑らかな関節動作・急激な出力変化（ジャーク）の抑制 |

> **Nav2 連携のための重要な追加工夫: `NavVelocityCommand` と「その場旋回サンプリング」**  
> 標準の速度サンプラだけでは $(v_x \approx 0, \omega_z \neq 0)$ の純粋な **その場旋回（Turn-in-place）** サンプルがほとんど出現しません。そこで `go2_nav_commands.py` において、**`rel_standing_envs = 0.10`（10% 完全停止）＋ `rel_turn_in_place_envs = 0.15`（15% その場旋回）** を明示的に混ぜ、Nav2 の旋回アクションやリカバリ挙動にも破綻なく応じられるポリシーに仕上げました。

---

## 6. まとめと次章へのつながり

- PPO は **Actor-Critic + GAE + Clipped Surrogate** により、高次元・不連続接触を含む 4 足歩行を安全に安定学習できる。
- Go2 にカメラ・LiDAR を搭載して Nav2 で自律走行させるには、**「水平維持 (`flat_orientation_l2`)」「自然な直立高さ (`base_height_l2 = -3.0, target=0.30`)」「停止と旋回の分離 (`stand_still` + `nav_feet_air_time` + その場旋回サンプル)」** の設計が鍵になる。

次の **[第4章: Isaac Lab での Go2 学習実行と評価](../04_isaac_lab_go2_training/README.md)** では、これらの設定を使って実際に GPU 並列学習を実行し、学習曲線・報酬内訳・エクスポート手順を詳しく確認します。
