# ambac-py

AMBAC の物理 AI ツールキットの Python 側です。使う人が書くクラスの型は Geant4 にならっています。

- 体の組み立て `BodyConstruction`、上限の登録 `LimitList`、基準の動き `MotionGenerator`
- 刻み・試行・全体の終わりに呼ぶ処理 `StepAction` / `TrialAction` / `RunAction`
- 実行の管理 `RunManager`（どのエンジンで回すかを選ぶ）

重い計算（エンジンの中や 1 kHz で回る部分）は [ambac-cpp](https://github.com/okamasaya/ambac-cpp)、センサーの受信や記録の道具は [ambac-rs](https://github.com/okamasaya/ambac-rs) にあります。

> 状態：M3（MuJoCo につなぐ）。API は変わります。
>
> 仕様（単位・並び・受け付けない入力・正解ベクトル・検証のはしご）は [spec/README.md](spec/README.md)、機械が要る重い作業は [spec/HEAVY_WORK.md](spec/HEAVY_WORK.md) にあります。C++・Rust はこの仕様と `spec/golden/` に合わせます。

## いま入っている部品

| モジュール | 中身 | 元（simulation_AMBAC） |
| --- | --- | --- |
| `ambac_py.models.pendulum` | 減衰つき振り子のジャイロから周期を逐次に推定（UKF / EKF、白色・AR(1) の雑音） | 番外編 02 `sims/bangai02_uc_ukf.py` |
| `ambac_py.models.lipm` | LIPM で重心を推定する、手書きの KF と UC-AutoMaiL の EKF / UKF（ω² も推定できる） | 段階 25・30 `sims/field21_walk.py`、`sims/field30_uc_automail.py` |
| `ambac_py.calib` | 数値ヤコビアン、NIS と自己相関（UC-AutoMaiL の診断の検算） | 同上 |
| `ambac_py.calib.kinematic_fit` / `sequential_fit` | kinematic fit 型の校正（測った量を誤差の範囲で動かし拘束を満たす当てはめ、共分散・χ²、逐次更新）。拘束の式は使う人が渡す | 段階 4 `sims/field04c_kinfit.py` |
| `ambac_py.limits` の `omega_c`・`theta_m`・`stop_reserve`・`Stopper` | 止めるために残すべき角（余力の式）と、範囲の端のストッパーの形（ばね・靭帯・逃がし） | 段階 36 `sims/field36_beyond.py` |
| `ambac_py.braking` の `l1_assess`・`l2_allocate`・`BrakeAllocator` | 止める動作の割り振り。L1：関節ごとの余りで「制御・靭帯・逃がし・硬い端」を判定。L2：質量行列で全部の関節のブレーキを一度に決める（上限つき最小二乗） | 新規。段階 37（docs/36）で検証：L2 は範囲の端を越える数を約 3 割減らす。予想（L1・L2）はまだ当てにならない |
| `ambac_py.braking` の `whip_assess`・`lookahead`・`lookahead_engine` | 振られの予想。L1w（1 回の計算）、M を固定した先読み、エンジンの複製を回す先読み | 段階 37 の続き（docs/36 §36.11〜）：M を固定した先読みは振られる関節を取り違える（F187）。エンジンを回す版は M3 で確かめる |

## Maya のプラグイン（ベータ）

キーフレームの動きをフレームごとに調べ、関節が止まれるかで色分けします（L1 だけ）。使い方は [integrations/maya/README.md](integrations/maya/README.md)。
テスター向けの zip は `python tools/make_maya_kit.py` で作れます（CI の `maya-kit` ジョブの成果物にもあります）。Python 3.11 以上（UC-AutoMaiL を使う部分は 3.12 以上）。

## 3D ビューア用バックエンド（Qt などの画面から使う）

リグ付きの 3D モデル（VRM / glTF / GLB、FBX は画面側で読んでボーン構造を送る）を、人体の部位表（de Leva 1996）で質量・慣性を付けた剛体の人型にして MuJoCo で動かし、ボーンの回転を WebSocket で画面に流します。画面側は物理を計算せず、受け取った回転をボーンに当てるだけです。物理エンジンの版上げ・差し替えはバックエンドの中だけで済みます。

- 画面側との約束：[spec/viewer_api.md](spec/viewer_api.md)（JSON-RPC 2.0 over WebSocket、日本語）
- 起動：`pip install -e ".[server]"` → `python -m ambac_py.server`（`AMBAC_SERVER_READY ws://127.0.0.1:8765` と 1 行出したら接続できる）
- 画面なしの検証：`python -m ambac_py.server verify [model.vrm]`（エンジン契約・質量の合計・姿勢の往復・保持・脱力）。エンジンを上げたら必ず通す
- 通信の見本：`python examples/viewer_client.py [model.vrm]`
- 中身：`ambac_py.rig`（ボーン → エンジンに依存しない剛体モデル → MJCF）、`ambac_py.server`（セッション・WebSocket・検証）。CPU だけで動きます
- 作る途中で失敗したこと：[spec/records/2026-12-09_F207-F211_viewer_backend.md](spec/records/2026-12-09_F207-F211_viewer_backend.md)

## エンジンとのつなぎ方（M2）

コアはエンジンを直接 import せず、`ambac_py.engine.EngineAdapter` の約束事だけでつながります。

| 種類 | メソッド | 中身 |
| --- | --- | --- |
| 必須 | `load` / `reset` / `state` / `apply` / `step(n)` | 体を読む、状態を置く・読む、トルクを置く（次に置くまで保持）、物理の刻みを n 回進める |
| dynamics | `mass_matrix` / `bias` | M(q)、h(q, q̇)（M q̈ + h = τ）。止める動作の割り振りに要る |
| passive | `set_passive(fn)` | 範囲の端のストッパーなどのトルクを、物理の刻みごとに足す |
| snapshot | `snapshot` / `restore` | 状態を保存して戻す（同じ結果がビット単位で再現する） |
| clone | `clone` | 独立したエンジンの複製。エンジンを回す先読み `braking.lookahead_engine` に使う |

- 単位は SI、ベクトルは `adapter.names`（体の関節の順）の numpy 配列。
- `ambac_py.engine.contract.check_adapter` が、どのアダプターにも同じ適合試験をかけます（MuJoCo・Unity などは M3 以降でこれを通す）。
- MuJoCo のアダプター `MujocoEngine`（`pip install "ambac-py[mujoco]"`）は適合試験を通り、同じ平面の腕でダミーと質量行列・偏りの力・動きが一致します（M のずれ 1e-10 以内）。MJCF のファイル・文字列、または平面の Body から MJCF を作って読みます。自前の MuJoCo のループには `MujocoEngine.attach(model, data, names)` でつなげます。
- ダミーのエンジン `DummyEngine` は numpy だけで、平面の多関節の腕（関節ごとに `parent` と `link_length`）の運動方程式を閉じた形で解きます。つながった腕（むちの効果）をエンジンなしで試験できます。

元のスクリプトと同じ入力で、出力がビット単位で一致することを simulation_AMBAC の `tools/ambac_m1_check.py` で確かめています。推定は UC-AutoMaiL を使うので `pip install "ambac-py[ml]"`、kinematic fit は scipy を使うので `"ambac-py[fit]"` で入れてください。

## 入れ方（開発中）

```bash
pip install -e ".[test]"
pytest
python examples/pendulum.py
```

追加の機能は extras で入れます：`fit`（iminuit）、`io`（uproot）、`mujoco`、`server`（ビューア用バックエンド）、`photo`（見本の写真・動画から姿勢を写す MediaPipe と PyAV。Linux は `apt install libegl1 libgles2` も要る、F231）、`ml`（UC-AutoMaiL）、`native`（C++ の核）。

## 使い方の形

```python
import ambac_py as ambac
from ambac_py import units as u

class Pendulum(ambac.BodyConstruction):
    def construct(self):
        return ambac.Body(name="pendulum", joints=[ambac.Joint("hinge", mass=0.2 * u.kg, length=1.0 * u.m)])

class Limits(ambac.LimitList):
    def construct_limits(self):
        self.add(ambac.JointLimit("hinge", torque=2.0 * u.N * u.m, speed=10 * u.rad / u.s))

run = ambac.RunManager(engine="dummy")
run.set_user(Pendulum(), Limits(), ambac.MotionGenerator())
result = run.beam_on(n_trials=1, duration=2.0 * u.s)
```

## 名称について
roitl(ロイル or ロイトゥル)で、正式名称は"Reach out Imagination to Life"でその頭文字より由来。asの由来は空想具現化より。
例：import roitl as mf

## ライセンス

Apache-2.0。詳しくは [LICENSE](LICENSE) と [NOTICE](NOTICE)。
