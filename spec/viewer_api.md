# AMBAC ビューア API 契約書（案 v0.2）

画面側（フロントエンド：3D 表示・操作画面）と、AMBAC のバックエンド（物理計算・判定）のあいだの約束です。
2026-12-11 から、画面側の本線は Godot 4 のポーズアプリ（simulation_AMBAC `apps/ambac-app/`）です。Qt のフロント（ChatGPT 担当）は止め、この約束の検証相手としてだけ残します。下の Qt の記述は、Qt で作るときの参考として残しています。
フロントはこの文書だけを見て作れるように書いています。バックエンドの中身（物理エンジンの種類や版）が変わっても、この約束は変えません。

- 状態：案 v0.4（2026-12-12 JST）。v0.4 で、見本の写真・動画から姿勢を写す `pose.from_image` / `pose.from_video`（§4.22、4.23）を足しました。v0.3 で `model.load` に、モデルの体積から重さを決める `options.mass_props` / `density`（§4.5）を足しました。v0.2（2026-12-11）で、止まったポーズを扱う `pose.set` / `check.stand` / `check.hold`（§4.19〜4.21）を足しました。v0.1 のメソッドはそのまま使えます。§9 に目指す立ち位置と 2D・スマホへの道筋。決まっていない点は「保留」と書いています。
- 実装：`ambac_py.server`（このリポジトリ）。起動は `python -m ambac_py.server`。
- 単位：中身はすべて SI（m, kg, s, rad, rad/s, N·m）。角度は **rad** で送ります（画面で度に直すのはフロントの仕事）。仕様全体の単位は [README.md](README.md) §1.1 と同じです。

---

## 0. 全体の形

```
┌──────────── Qt フロント（ChatGPT 担当） ────────────┐
│ 3D 表示（Qt Quick 3D など）・モデル読み込み・UI       │
│ ボーンの回転を受け取って、スキンメッシュに当てるだけ   │
└───────────────┬────────────────────────────────────┘
                │ WebSocket（ws://127.0.0.1:8765）、JSON テキスト
┌───────────────┴──────── バックエンド（Claude 担当） ┐
│ ambac_py.server                                        │
│  ├ rig    : ボーン → 剛体モデル（質量・慣性・可動域）   │
│  ├ engine : 物理エンジンの差し替え口（MuJoCo, dummy…） │
│  ├ check  : 止まれるか判定（braking）・限界の余裕       │
│  └ verify : 画面なしの検証ランナー                      │
└────────────────────────────────────────────────────────┘
```

- フロントは物理を一切計算しません。モデルのボーン構造を渡し、ボーンの回転を受け取って表示します。
- 物理エンジンの更新・差し替えはバックエンドの中だけで済みます（`engine.select`）。フロントは作り直し不要です。
- FBX はバックエンドでは読みません（FBX SDK は配布条件が厳しいため）。FBX は Qt 側（Assimp など）で読み、ボーン構造を §3.2 の形で送ってください。glTF / GLB / VRM はファイルの場所を送るだけでも読めます。

## 1. 起動と接続

1. フロントがバックエンドを子プロセスとして起動します（QProcess）。

   ```
   python -m ambac_py.server --host 127.0.0.1 --port 8765
   ```

   ポートを `--port 0` にすると空いている番号を自動で選びます。
2. 準備ができると、バックエンドは標準出力に **1 行だけ** 次を出します。フロントはこの行を待ってから接続します。

   ```
   AMBAC_SERVER_READY ws://127.0.0.1:8765
   ```

3. フロントは QWebSocket で接続し、最初に `server.hello` を送ります。
4. 終了は `server.shutdown` を送るか、プロセスを止めます。

接続は 1 本を想定します（2 本目以降も動きますが、モデルとシミュレーションは全員で共有）。

## 2. メッセージの形（JSON-RPC 2.0）

すべて WebSocket のテキストフレームに JSON を 1 つずつ入れます。形は JSON-RPC 2.0 です。

**要求（フロント → バックエンド）**

```json
{"jsonrpc": "2.0", "id": 7, "method": "model.load", "params": {"path": "C:/models/alicia.vrm"}}
```

**返事（バックエンド → フロント）**：`id` が同じものが必ず 1 つ返ります。

```json
{"jsonrpc": "2.0", "id": 7, "result": {"model_id": "m1", "...": "..."}}
{"jsonrpc": "2.0", "id": 7, "error": {"code": -32003, "message": "ファイルが読めません", "data": {"path": "..."}}}
```

**通知（バックエンド → フロント、`id` なし）**：再生中の姿勢などを流します。返事は不要です。

```json
{"jsonrpc": "2.0", "method": "pose.frame", "params": {"t": 1.25, "...": "..."}}
```

- `id` は整数か文字列。フロントが決めます。
- 通知はフロントからも送れます（`id` を付けなければ返事は来ません）。高頻度の `pose.target` は通知で送るのが基本です。
- 知らないキーは無視してください（バックエンドも無視します）。後で項目を足しても壊れないようにするためです。

### 2.1 エラー番号

| code | 意味 |
| --- | --- |
| -32700 | JSON として読めない |
| -32600 | 要求の形が違う |
| -32601 | そのメソッドはない |
| -32602 | 引数が違う（足りない・型が違う・NaN など） |
| -32603 | バックエンド内部のエラー |
| -32001 | モデルが読み込まれていない |
| -32002 | そのエンジンは使えない（未インストールなど） |
| -32003 | ファイルが読めない・形式が違う |
| -32004 | 人型ボーンの対応付けが足りない（`data.missing` に足りないボーン名） |
| -32005 | 数値が壊れた（シミュレーションが発散した）。`sim.reset` で戻せます |

## 3. 座標と回転の約束

### 3.1 座標系

フロントとのやりとりは **glTF と同じ座標系** に揃えます。

- 右手系、**+Y が上**、長さは **m**。
- キャラクターの「体の向き」は §3.3 のとおり。
- 回転は四元数 **`[x, y, z, w]`**（glTF と同じ並び）。
  Qt の `QQuaternion` はコンストラクタが `(scalar, x, y, z)` の順なので、`QQuaternion(q[3], q[0], q[1], q[2])` と並べ替えてください。
- 位置は `[x, y, z]`（m）。

### 3.2 ボーン構造（skeleton）

フロントが FBX などを自分で読んだときに送る形です。glTF/VRM のパスを送る場合は、バックエンドが同じものを自分で作ります。

```json
{
  "unit_scale": 1.0,
  "bones": [
    {"name": "Hips", "parent": null, "t": [0, 0.95, 0], "r": [0, 0, 0, 1], "s": [1, 1, 1], "humanoid": "hips"},
    {"name": "Spine", "parent": "Hips", "t": [0, 0.1, 0], "r": [0, 0, 0, 1], "humanoid": "spine"},
    {"name": "LeftUpLeg", "parent": "Hips", "t": [0.09, -0.05, 0], "r": [0, 0, 0, 1], "humanoid": "leftUpperLeg"}
  ]
}
```

| 項目 | 型 | 意味 |
| --- | --- | --- |
| `unit_scale` | number | ファイルの長さの単位を m に直す倍率（cm のモデルなら 0.01）。省略時 1 |
| `bones[].name` | string | ボーン（ノード）の名前。モデル内で重複しないこと |
| `bones[].parent` | string \| null | 親ボーンの名前。根は null |
| `bones[].t` | [x,y,z] | **休み姿勢（rest / バインド姿勢）** での、親から見た位置（glTF の node.translation と同じ意味） |
| `bones[].r` | [x,y,z,w] | 休み姿勢での、親から見た回転（node.rotation） |
| `bones[].s` | [x,y,z] | 拡大縮小（省略時 [1,1,1]）。一様でない拡大は保留（警告を返す） |
| `bones[].humanoid` | string \| null | 人型ボーン名（§3.4）。分からなければ null（バックエンドが名前から推定） |

- ボーンの並びは親が子より先にくること。
- 休み姿勢は **T ポーズ**（腕が水平、手のひら下）を前提にしています。A ポーズのモデルも動きますが、可動域の既定値（§6）がずれます（保留：A ポーズの自動補正）。

### 3.3 体の向き

可動域や判定は「体の向き」で決めた軸で書きます。

- **体の座標**：+X = キャラクターの **左**、+Y = 上、+Z = キャラクターの **正面**（glTF の標準。VRM 1.0 もこれ）。
- VRM 0.x のモデルは −Z を向いているので、バックエンドが自動で 180° 回して扱います。それ以外で向きが違うときは `model.load` の `facing` で指定します（`"+z"` または `"-z"`）。

### 3.4 人型ボーン名

VRM の humanoid ボーン名を使います（大文字小文字も同じ）。物理で動かすのはこの一覧のボーンだけです。指・髪・揺れ物などそれ以外のボーンは、親にくっついたまま動きます。

必須：`hips, spine, head, leftUpperArm, leftLowerArm, leftHand, rightUpperArm, rightLowerArm, rightHand, leftUpperLeg, leftLowerLeg, leftFoot, rightUpperLeg, rightLowerLeg, rightFoot`

任意：`chest, upperChest, neck, leftShoulder, rightShoulder, leftToes, rightToes`

`humanoid` が null のボーンは、名前から推定します（VRM のファイル内の対応表、Mixamo の `mixamorig:LeftArm` 形式、`Left_UpperArm` / `UpperArm_L` などの一般的な形）。推定結果は `model.load` の返事の `bones[].humanoid` で確認できます。

## 4. メソッド一覧

| メソッド | 用途 |
| --- | --- |
| `server.hello` | 接続確認・版の確認 |
| `server.shutdown` | バックエンドを終わる |
| `engine.list` / `engine.select` | 物理エンジンの一覧・切り替え |
| `model.load` | モデル（ボーン構造）を読み込み、物理モデルを作る |
| `model.info` | 今のモデルの中身（質量・関節・可動域） |
| `model.export` | 作った物理モデルを MJCF / JSON で出す（検証用） |
| `limits.get` / `limits.set` | 可動域・トルク上限・速さ上限の読み書き |
| `sim.reset` / `sim.step` / `sim.play` / `sim.pause` | 時間を進める |
| `sim.set_mode` | 動かし方（脱力・姿勢保持・追従） |
| `pose.target` | 追従させたい姿勢を渡す（アニメーション・手で動かした姿勢） |
| `clip.load` / `clip.play` | アニメーションをまとめて渡して再生 |
| `stream.subscribe` | 姿勢をどの頻度で流すか |
| `check.braking` | 今の動きで各関節が止まれるか判定 |
| `pose.set` | 物理を進めずに姿勢をそのまま置く（可動域の外は端に寄せる）（v0.2） |
| `pose.from_image` | 見本の写真の人の姿勢をモデルに写す（MediaPipe、可動域の中）（v0.4） |
| `pose.from_video` | 見本の動画から、コマごとに姿勢を写し、コマごとに立てるかを判定する（v0.4） |
| `check.stand` | 今の姿勢で床に置いたとき、重心が支持多角形の中にあるか（v0.2） |
| `check.hold` | 今の姿勢を重力に逆らって保つ関節トルクと、トルク上限の比（v0.2） |
| `verify.run` | 画面なしの検証（エンジンの適合確認など） |

以下、`params` と `result` の形です。省略できる項目には既定値を書いています。

### 4.1 `server.hello`

```json
// params
{"client": "ambac-qt", "client_version": "0.1.0", "protocol": "0.1"}
// result
{"protocol": "0.2", "server": "ambac_py.server", "server_version": "0.0.1.dev0",
 "engines": ["mujoco", "dummy"], "engine": "mujoco"}
```

`protocol` の左の数字（ここでは 0）が違うときは、互換がないので接続をやめてください。右の数字だけの違いは互換があります。

### 4.2 `server.shutdown`

`params` なし。`result` は `{}`。返事を送ったあとプロセスが終わります。

### 4.3 `engine.list`

```json
// result
{"engines": [
  {"name": "mujoco", "available": true, "version": "4.1.0",
   "capabilities": ["dynamics", "passive", "snapshot", "clone", "contact", "floating_base"]},
  {"name": "dummy", "available": true, "version": "ambac",
   "capabilities": ["dynamics", "passive", "snapshot", "clone"], "note": "平面の検算用。人型の3次元モデルは不可"}
], "current": "mujoco"}
```

### 4.4 `engine.select`

```json
// params
{"engine": "mujoco", "dt": 0.001}
// result
{"engine": "mujoco", "dt": 0.001, "reloaded": true}
```

- `dt`：物理の刻み [s]。既定 0.001。
- モデルが読み込み済みなら、新しいエンジンで作り直します（姿勢は初期化）。

### 4.5 `model.load`

ファイルの場所を送る形か、ボーン構造を送る形の、どちらか一方です。

```json
// params（ファイル）
{"path": "C:/models/alicia.vrm",
 "options": {"total_mass": 60.0, "sex": "female", "root": "fixed", "floor": true, "facing": "auto"}}

// params（ボーン構造）
{"skeleton": { /* §3.2 */ },
 "options": {"total_mass": 70.0, "sex": "male"}}
```

| options | 既定 | 意味 |
| --- | --- | --- |
| `total_mass` | 60.0 | 全身の質量 [kg]。各部位の質量は人体の部位表で割り振ります（§6） |
| `sex` | `"male"` | 部位表の男女別（`"male"` / `"female"`） |
| `height` | null | 身長 [m]。null ならボーンから測る |
| `root` | `"fixed"` | 腰（hips）を空中に固定するか（`"fixed"`）、自由にするか（`"free"`：重力で倒れる） |
| `floor` | true | 床（y = 0）を置くか |
| `facing` | `"auto"` | 体の正面。`"auto"` / `"+z"` / `"-z"` |
| `mass_props` | null | （v0.3）モデルの体積から測った、ボーンごとの体積・重心・慣性。あれば部位表の代わりに使います（下） |
| `density` | 1000.0 | （v0.3）`mass_props` のときの密度 [kg/m³]。`total_mass` を渡さなければ、全身の質量 = 密度 × 体積 |

`mass_props`（v0.3）は、フロントがメッシュの中を細かく区切って、それぞれを一番近いボーンに割り当てて測ったものです。

```json
"mass_props": {
  "leftUpperArm": {"volume": 0.0014, "com": [0.31, 1.40, 0.0],
                   "inertia": [1.2e-7, 9.6e-6, 9.6e-6, 0.0, 0.0, 0.0]}
}
```

- 座標と単位は `skeleton` と同じ（モデルの根元の座標、ファイルの単位。`unit_scale` で m に直します）。休み姿勢のメッシュで測ります。
- `volume`：体積。`com`：その部分の重心。`inertia`：その部分の重心まわりの慣性を、密度 1 として xx, yy, zz, xy, xz, yz の順に。
- 人型でないボーン（指、髪、ねじれ用のボーンなど）の分は、一番近い人型の祖先のボーンにまとめます。体積のない人型ボーンには、ごく小さい質量を置きます。
- `total_mass` を一緒に渡すと、比率はそのままで合計をその値にそろえます（関節のトルク上限もこの合計に合わせます）。
- 結果の `mass_source` は `"volume"`（部位表なら `"table"`）。

```json
// result
{"model_id": "m1",
 "name": "alicia",
 "height": 1.48, "total_mass": 60.0, "mass_source": "table",
 "bones": [
   {"name": "J_Bip_C_Hips", "humanoid": "hips", "simulated": true},
   {"name": "J_Bip_L_UpperArm", "humanoid": "leftUpperArm", "simulated": true},
   {"name": "J_Sec_Hair1_01", "humanoid": null, "simulated": false}
 ],
 "segments": [
   {"bone": "J_Bip_L_UpperArm", "humanoid": "leftUpperArm", "mass": 1.53, "length": 0.25,
    "com": [0.14, 0.0, 0.0], "inertia": [0.0010, 0.0089, 0.0089]}
 ],
 "joints": [
   {"name": "leftUpperArm.x", "bone": "J_Bip_L_UpperArm", "axis": "x",
    "lo": -1.571, "hi": 1.571, "torque": 51.4, "speed": 12.0}
 ],
 "warnings": ["leftToes がないので、足の長さは推定しました"]}
```

- `segments[].com`：ボーンの位置から見た重心 [m]、ボーン自身の座標（休み姿勢）で。
- `segments[].inertia`：重心まわりの慣性モーメント [kg·m²]、部位の長さ方向・横・横の順。
- `joints[]`：物理で使う関節（1 自由度ずつ）。名前は `<人型ボーン名>.<軸>`、軸は体の座標（§3.3）の x / y / z。肩や股は 3 つ、膝は 1 つ、などです（§6）。
- 読み込みに失敗したら、エラー -32003（ファイル）か -32004（ボーン不足）を返します。

### 4.6 `model.info`

`params` なし。`result` は `model.load` の返事と同じ形（今の可動域を反映）。

### 4.7 `model.export`

```json
// params
{"format": "mjcf"}      // "mjcf" | "json"
// result
{"format": "mjcf", "text": "<mujoco model=\"alicia\"> ... </mujoco>"}
```

検証用です。MuJoCo の viewer で同じモデルを開いて確かめられます。URDF は保留。

### 4.8 `limits.get` / `limits.set`

```json
// limits.get result、limits.set params（一部だけ送ればよい）
{"joints": {
  "leftLowerArm.y": {"lo": -2.53, "hi": 0.0, "torque": 34.3, "speed": 12.0},
  "leftUpperLeg.x": {"lo": -2.09, "hi": 0.52}
}}
// limits.set result
{"updated": ["leftLowerArm.y", "leftUpperLeg.x"]}
```

- `lo` < `hi` [rad]、`torque` > 0 [N·m]、`speed` > 0 [rad/s]。守られていないとエラー -32602。
- 変えると物理モデルを作り直します（姿勢はそのまま引き継ぎ）。

### 4.9 `sim.reset`

```json
// params（すべて省略可）
{"pose": {"bones": {"J_Bip_L_UpperArm": [0, 0, 0.38, 0.92]}}, "root": {"pos": [0, 0.95, 0], "rot": [0, 0, 0, 1]}}
// result
{"t": 0.0, "playing": false}
```

`pose.bones` の形は `pose.target`（§4.13）と同じ。省略時は休み姿勢。

### 4.10 `sim.step`

```json
// params
{"n": 10}        // 物理の刻みを n 回進める（既定 1）
// result
{"t": 0.010}
```

進めたあと、購読していれば `pose.frame` も 1 つ届きます。

### 4.11 `sim.play` / `sim.pause`

```json
// sim.play params
{"speed": 1.0}   // 実時間に対する倍率（0.25 でスロー）。計算が追いつかないときは遅れて流れ、pose.frame の realtime_factor に出ます
// result
{"playing": true}
```

`sim.pause` は `params` なし、`{"playing": false}` を返します。

### 4.12 `sim.set_mode`

```json
// params
{"mode": "track", "stiffness": 1.0}
// result
{"mode": "track"}
```

| mode | 動き |
| --- | --- |
| `"limp"` | 脱力。重力と可動域の端だけで動く（ラグドール） |
| `"hold"` | 休み姿勢を保とうとする（トルク上限つき） |
| `"track"` | `pose.target` / `clip` の姿勢を追いかける（トルク上限つき）。アニメーションが物理的にできるかの確認に使います |

`stiffness`：追従の固さの倍率（既定 1.0）。

### 4.13 `pose.target`（通知で送るのが基本）

```json
{"jsonrpc": "2.0", "method": "pose.target", "params": {
  "bones": {"J_Bip_L_UpperArm": [0, 0, 0.38, 0.92], "J_Bip_L_LowerArm": [0, -0.6, 0, 0.8]},
  "root": {"pos": [0, 0.95, 0], "rot": [0, 0, 0, 1]}}}
```

- `bones`：**モデルのボーン名** → そのボーンの、親から見た回転 `[x,y,z,w]`（glTF の node.rotation と同じ意味。休み姿勢との差ではなく、回転そのもの）。
- 送らなかったボーンは、前の目標のまま。人型でないボーンは無視します。
- `root` は `root: "free"` のときは無視します（保留：腰を目標へ引っぱる補助）。
- 可動域の外の姿勢も受け付けます。追いかけた結果、端で止まるかどうかが判定の対象です。

### 4.14 `clip.load` / `clip.play`

```json
// clip.load params
{"name": "jump", "frames": [
  {"t": 0.0, "bones": {"J_Bip_L_UpperArm": [0, 0, 0.38, 0.92]}},
  {"t": 0.033, "bones": {"J_Bip_L_UpperArm": [0, 0, 0.40, 0.91]}}
], "loop": false}
// result
{"name": "jump", "frames": 2, "duration": 0.033}

// clip.play params
{"name": "jump", "speed": 1.0}
// result
{"playing": true}
```

`clip.play` は `mode` を `"track"` にして、時間に合わせて目標を補間します（球面線形補間）。

### 4.15 `stream.subscribe`

```json
// params
{"fps": 60, "fields": ["pose", "checks"]}
// result
{"fps": 60, "fields": ["pose", "checks"]}
```

- `fps`：`pose.frame` を流す頻度（1〜240、既定 60）。物理の刻みとは別です。
- `fields`：`"pose"`（ボーンの回転）、`"joints"`（関節角・速さ・トルク）、`"checks"`（判定の色）。

### 4.16 通知 `pose.frame`（バックエンド → フロント）

```json
{"jsonrpc": "2.0", "method": "pose.frame", "params": {
  "t": 1.250, "frame": 75, "realtime_factor": 0.98,
  "root": {"bone": "J_Bip_C_Hips", "pos": [0, 0.93, 0.01], "rot": [0, 0.02, 0, 1]},
  "bones": {"J_Bip_C_Hips": [0, 0.02, 0, 1], "J_Bip_L_UpperArm": [0, 0, 0.38, 0.92]},
  "translations": {"J_Bip_C_Hips": [0, 0.93, 0.01]},
  "joints": {"leftUpperArm.z": {"q": 0.78, "qd": -0.3, "tau": 12.1}},
  "checks": {"J_Bip_L_LowerArm": {"level": "warn", "joint": "leftLowerArm.y", "reserve": -0.05, "layer": "ligament"}}
}}
```

フロントがすることは次の 2 つだけです。

1. `bones` の各ボーンの **ローカル回転（node.rotation）をこの値に置き換える**。書いていないボーンは休み姿勢のまま。
2. `translations` にあるボーン（ふつうは hips だけ）の **ローカル位置（node.translation）をこの値に置き換える**。単位はモデルのファイルの単位（`unit_scale` で m に直す前の値）なので、そのまま入れられます。

`root.pos` はワールド座標の m（カメラの追従などに使ってください）。

`checks`：ボーンごとの判定（`"checks"` を購読したとき）。

| level | 色の例 | 意味 |
| --- | --- | --- |
| `"ok"` | 色なし | 関節の力だけで可動域の中で止まれる |
| `"warn"` | 黄 | 止まりきれず、可動域の端の外（靭帯・ストッパー）に入る |
| `"over"` | 赤 | 端の外でも止まりきれない（壊れる・関節が外れる相当） |

`reserve`：止まれる余裕 [rad]（負なら足りない）。可動域の端で休んでいる関節（休み姿勢の膝・肘）を毎回黄色にしないため、余裕が −1° より小さいときだけ `warn` / `over` にします。`layer`：どこで止まるか（`control` / `ligament` / `fuse` / `over`）。1 つのボーンに関節が複数あるときは一番悪いものを出します。`"ok"` のボーンは省きます。

### 4.16b 通知 `sim.stopped` と `log`（バックエンド → フロント）

```json
{"jsonrpc": "2.0", "method": "sim.stopped", "params": {"reason": "clip_end", "clip": "jump"}}
{"jsonrpc": "2.0", "method": "sim.stopped", "params": {"reason": "error", "code": -32005, "message": "the simulation diverged; call sim.reset"}}
{"jsonrpc": "2.0", "method": "log", "params": {"level": "error", "method": "pose.target", "code": -32602, "message": "..."}}
```

- `sim.stopped`：再生が止まったとき（クリップの終わり `clip_end`、エラー `error`）。再生ボタンの表示を戻してください。
- `log`：通知（`id` なし）で送った要求がエラーになったとき。返事の代わりにこれが届きます。

### 4.17 `check.braking`

今の状態から、全関節がブレーキをかけたときに止まれるかを、少し先まで計算して判定します（`ambac_py.braking`）。

```json
// params
{"delay": 0.02, "method": "l1"}   // delay: 感知から制動までの遅れ [s]、method: "l1"（関節ごと）| "lookahead"（エンジンで先読み）
// result
{"t": 1.25, "method": "l1", "delay": 0.02,
 "joints": [
   {"name": "leftLowerArm.y", "bone": "J_Bip_L_LowerArm", "level": "warn", "layer": "ligament",
    "reserve": -0.05, "q": -2.4, "qd": -6.0}
 ],
 "summary": {"ok": 52, "warn": 1, "over": 0}}
```

`"lookahead"` では `reserve` は「0.3 秒先までに可動域の端を越える最大の深さ」の符号を反転したものです。エンジンの複製で先読みするので重くなります（1 回 数十〜数百 ms）。ボタンで 1 回呼ぶ使い方にしてください。

### 4.18 `verify.run`

画面なしの検証です。同じものをコマンド `python -m ambac_py.server verify` でも動かせます。

```json
// params
{"suite": "quick"}     // "quick" | "engine" | "model"
// result
{"suite": "quick", "passed": true, "items": [
  {"name": "engine.contract", "passed": true, "detail": "mujoco 4.1.0: 12/12"},
  {"name": "model.mass_sum", "passed": true, "detail": "60.000 kg"},
  {"name": "model.rest_settle", "passed": true, "detail": "hold 2 s: max drift 0.4 deg"}
 ], "elapsed": 1.8}
```

| suite | 中身 |
| --- | --- |
| `"engine"` | 今のエンジンがエンジン契約（`engine.contract.check_adapter`）を満たすか |
| `"model"` | 今のモデル：質量の合計、慣性が正、休み姿勢で `hold` 2 秒が発散しないか、姿勢の往復（目標 → 関節角 → 回転）が戻るか |
| `"quick"` | 上の 2 つ |

### 4.19 `pose.set`（v0.2）

物理を進めずに、姿勢をそのまま置きます（ポーズ付けの画面向け）。速さは 0 にし、追従の目標（`pose.target`）も同じ姿勢にします。

```json
// params
{"bones": {"leftUpperArm": [0, 0, -0.87, 0.5]}, "clamp": true}
// result
{"t": 0.0, "clamped": ["leftUpperArm.z"],
 "bones": {"leftUpperArm": [0, 0, -0.707, 0.707], "...": "..."}}
```

- `bones` の形と意味は `pose.target`（§4.13）と同じ。送らなかったボーンは今の目標のまま。
- `clamp`（既定 true）：可動域の外の角度を端に寄せます。寄せた関節の名前が `clamped` に入ります。false なら寄せません（判定を試すとき）。
- `bones`（返事）：寄せたあとの、物理で動かすボーンすべてのローカル回転。画面はこれをそのまま当てれば、バックエンドと同じ姿勢になります。返事のあと `pose.frame` も 1 つ届きます（購読していれば）。

### 4.20 `check.stand`（v0.2）

今の姿勢の体を、そのまま床に下ろしたとき（一番低い当たり判定が床に触れるまで上下に動かす）、倒れずに立てるかを判定します。重心の真下が支持多角形（床に触れている点の凸包）の中にあれば立てます。重力だけの静的な判定で、筋力や動きは見ません（`check.hold`、`check.braking` を使ってください）。

```json
// params（すべて省略可）
{"use": "state", "tol": 0.01}   // use: "state"（今の物理の姿勢）| "target"（目標の姿勢）、tol: 床に触れているとみなす高さ [m]
// result
{"standing": true, "margin": 0.081,
 "com": [0.0, 0.9995, 0.0016],
 "support": [[-0.126, 0.0, -0.044], [-0.09, 0.0, -0.080], "..."],
 "contacts": ["leftFoot", "rightFoot"], "lift": 0.0089}
```

- `margin` [m]：重心の真下から支持多角形の縁までの距離。正なら中、負なら外（どれだけ外か）。
- `com` [m]：床に下ろしたあとの全身の重心（ワールド座標）。`support`：支持多角形の頂点（床の上、反時計回り）。画面に重心の点と多角形の線を描くのに使います。
- `contacts`：床に触れているボーン。`lift` [m]：床に下ろすために上下に動かした量。
- 当たり判定は MuJoCo のモデルと同じカプセル（足はかかとの球つき、F214）です。

### 4.21 `check.hold`（v0.2）

今の姿勢を、重力に逆らって止めておくのに要る関節トルクを、関節ごとのトルク上限と比べます。腰（hips）は支えられている前提です（フィギュアのスタンドで腰を持っている状態）。脚は自分の重さだけを持ちます。脚で立つ判定は `check.stand` です。

```json
// params（省略可）
{"use": "state"}
// result
{"t": 0.0, "ok": true,
 "worst": {"name": "leftShoulder.z", "bone": "leftShoulder", "tau": 12.9, "limit": 51.4, "ratio": 0.25},
 "joints": [{"name": "leftShoulder.z", "bone": "leftShoulder", "tau": 12.9, "limit": 51.4, "ratio": 0.25}, "..."]}
```

- `tau` [N·m]：関節の +軸まわりに関節が出すべきトルク。`ratio` = |tau| / limit。1 を超えたら保てません（`ok` が false）。`joints` は `ratio` の大きい順。
- 計算は numpy だけの静力学（`ambac_py.rig.statics`）で、MuJoCo の重力項と 1e-6 N·m 以内で一致することを試験で確かめています。

### 4.22 `pose.from_image`（v0.4）

見本の写真の人の姿勢を、モデルに写します（ポーズ付けの手始め。あとは手で直す）。写真の人の 33 点を MediaPipe Pose Landmarker
（Apache-2.0、`pip install "ambac-py[photo]"`）で読み、手足の向きが同じになる関節の角度を、可動域の中で最小二乗で求めます
（`ambac_py.rig.photo`）。体の比率は写真とモデルで違うので、位置ではなく向きを合わせます。結果は `pose.set` と同じく置かれます。

```json
// params
{"path": "C:/photos/pose.jpg", "apply": true, "min_visibility": 0.5}
// または、点を自分で読んだとき（スマホで MediaPipe を動かすとき）
{"landmarks": {"world": [[x, y, z], "... 33 点"], "visibility": [1.0, "..."]}}
// result
{"t": 0.0,
 "bones": {"leftUpperArm": [0, 0, -0.1, 0.99], "...": "..."},
 "angles": {"leftUpperLeg": {"x": 0.28, "y": -0.19, "z": 0.79}, "...": "..."},
 "fit": {"rms_deg": 5.3, "worst": "leftFoot", "limb_error_deg": {"leftUpperArm": 0.1, "...": "..."},
         "at_limit": ["leftUpperLeg.z"], "hidden": [], "planted": ["left", "right"], "yaw": 19.8},
 "image": {"size": [1000, 667], "points": [[0.46, 0.43], "..."], "visibility": ["..."], "names": ["nose", "..."]},
 "world": [["..."]]}
```

- `path`：画像（JPEG / PNG）。初回は MediaPipe のモデルファイル（9 MB）を配布元から取りに行き、`~/.cache/ambac_py/` に置きます。`model` で場所を渡せます。
- `landmarks.world`：MediaPipe の world landmarks の形（腰の中央が原点、m、x＝画像の右、y＝下、z＝カメラから遠ざかる向き）。
- `apply`（既定 true）：false なら置かずに答えだけ返します。
- `angles`：姿勢ファイル（ambac-pose v1）の `angles` と同じ形（モデルのボーン名、軸ごとの rad）。画面のつまみはこれを使います。
- `fit.limb_error_deg`：手足ごとの、写真とモデルの向きのずれ [°]。`at_limit`：可動域の端で止まった関節（休み姿勢が端の膝・肘は除く）。
  `hidden`：写真で見えなかった（visibility < `min_visibility`）手足。今の角度のまま。`planted`：写真で床にある足。両足なら両足の高さをそろえます。
  `yaw`：写真の人の、カメラに対する体の回り [°]。モデルの腰は回さず、まっすぐのままです（`check.stand` は腰の回りを見ないため）。
- `image`（`path` のときだけ）：画像の上の 33 点（0〜1）。画面で写真に重ねて描くのに使います。
- 1 枚の写真には限りがあります：カメラの向きの奥行きは推定、隠れた手足は読めない、腕のねじれは点から見えない、カメラは水平と仮定。
  うまくいかなかったことは spec/records/2026-12-12_F231-F235_photo_pose.md。

### 4.23 `pose.from_video`（v0.4）

動画の人の姿勢を、コマごとにモデルに写します。MediaPipe を VIDEO モード（コマの間で人を追う）で動かし、点の揺れを前後のコマで
ならしてから（F239）、前のコマの答えから解き始めて写します（速く、コマの間で解が飛ばない、F240）。コマごとに `check.stand` と同じ判定も返します。
最初のコマの姿勢が置かれます。ほかのコマは、画面が `pose.set` に `bones` を渡して置きます。

```json
// params
{"path": "C:/videos/kick.mp4", "fps": 10, "max_frames": 150, "smooth": 0.3, "thumb_width": 240}
// または、点を自分で読んだとき
{"landmarks": [{"t": 0.0, "world": [["x", "y", "z"], "... 33 点"], "visibility": ["..."]}, "..."]}
// result
{"t": 0.0, "size": [1280, 720], "smooth_frames": 3,
 "summary": {"frames": 40, "found": 40, "falls": 0, "min_margin": 0.032, "jitter_deg": 0.28},
 "frames": [{"t": 0.0, "found": true, "angles": {"...": "..."}, "bones": {"...": "..."},
             "stand": {"standing": true, "margin": 0.04, "lift": 0.0},
             "fit": {"rms_deg": 5.2, "worst": "leftFoot", "at_limit": [], "hidden": [], "planted": ["left", "right"]},
             "image": {"points": ["..."], "visibility": ["..."]}, "thumb_png": "iVBORw0..."}, "..."]}
```

- `fps`（1〜30、既定 10）：1 秒に何コマ読むか。`max_frames`（既定 150）：読むコマの上限。
- `smooth` [s]（0〜2、既定 0.3）：点をならす幅（前後それぞれ）。0 でならさない。速い動きでは小さく。
- `thumb_width`（0〜640、既定 240）：コマの縮小画像（PNG、base64）の幅。Godot は mp4 を読めないので、画面はこれを写真の場所に出します。0 で送らない。
- `found`：そのコマで人が見つかったか。見つからなければ前のコマの姿勢のままです。
- `summary.falls`：「倒れる」コマの数。`jitter_deg`：関節の角度のコマごとの変化の平均 [°]（揺れの目安）。
- 時間がかかります（CPU で 1 コマ約 1 秒）。動画の読み込みは PyAV（BSD、中の FFmpeg は LGPL）。

## 5. 典型的な流れ

```
フロント                              バックエンド
  │ (起動・READY 行を待つ)               │
  │── server.hello ─────────────────────▶│
  │◀──────────────── result（engines）───│
  │── model.load {path:"...vrm"} ───────▶│  ボーン → 剛体モデル → MuJoCo
  │◀──────────── result（bones, joints）─│
  │── stream.subscribe {fps:60} ────────▶│
  │── sim.set_mode {mode:"track"} ──────▶│
  │── clip.load {...} / clip.play ──────▶│
  │◀────────── pose.frame（60 回/秒）─────│  フロントはボーン回転を当てるだけ
  │◀────────── pose.frame ...            │  checks が warn/over のボーンを色付け
  │── sim.pause ────────────────────────▶│
  │── check.braking {delay:0.02} ───────▶│
  │◀──────────────── result（判定表）────│
```

## 6. 人体の部位表と可動域（バックエンドの既定値）

フロントは知らなくてよい部分ですが、画面に出すときの参考に載せます。値はすべて `limits.set` で変えられます。

- 部位の質量比・重心の位置・回転半径：de Leva (1996) の表（Zatsiorsky–Seluyanov の値を関節中心基準に直したもの）を使います。出典と値は `ambac_py/rig/segments.py` に書いています。
- 胴は 3 つ（下胴 = hips、中胴 = spine、上胴 = chest）に分けます。chest がないモデルは spine に足します。頭（首を含む）は head に載せます。
- 可動域の既定値は一般的な関節可動域（成人の参考値）を、T ポーズ・体の座標の軸に置き直したものです（`ambac_py/rig/humanoid.py`）。度で書くと次のとおり（API は rad）。

| 人型ボーン | 関節（軸） | 既定の可動域（度） |
| --- | --- | --- |
| spine | x 前屈+ / y ねじり / z 側屈 | x −25〜45, y ±30, z ±25 |
| chest / upperChest | 同上 | x −15〜30, y ±20, z ±15 |
| neck | 同上 | x −50〜60, y ±70, z ±40 |
| head | 同上 | x −20〜30, y ±20, z ±15 |
| 肩（shoulder） | y / z | y ±15, z ±20 |
| 上腕（upperArm、左） | x ねじり / y 前後 / z 上下 | x ±90, y −130〜45, z −90〜90 |
| 前腕（lowerArm、左） | x 回内・回外 / y 曲げ | x ±80, y −145〜0 |
| 手（hand、左） | y 橈屈・尺屈 / z 掌屈・背屈 | y ±30, z −80〜70 |
| 太もも（upperLeg、左） | x 前後 / y ねじり / z 開閉 | x −120〜30, y ±40, z −30〜45 |
| すね（lowerLeg） | x 曲げ | x 0〜145 |
| 足（foot、左） | x 背屈・底屈 / y / z | x −20〜50, y ±15, z ±25 |
| つま先（toes） | x | x −60〜30 |

右側は左右の鏡写しです（y と z の符号が逆）。トルク上限は部位ごとの目安を全身質量 70 kg 基準で比例させた仮の値で、速さ上限は 12 rad/s（仮）です。

## 7. 決まっていないこと（保留）

- 姿勢を送る量が多いとき（240 fps・多数のボーン）のバイナリ形式。今は JSON だけ。
- `root: "free"` での立たせ方（バランス制御）。今は倒れるのが正しい動きです。
- A ポーズのモデルの可動域の自動補正。
- URDF の書き出し、MuJoCo 以外の 3 次元エンジン（PyBullet など）の追加。エンジンの差し替え口は用意済み（§8）。
- 指の物理（今は手に固定）。

## 8. バックエンドの中の差し替え口（参考）

```
ボーン構造（glTF / VRM / skeleton JSON）
   └─ rig.load_*        : ボーンを読んで人型ボーンに対応付け
       └─ rig.RigModel  : エンジンに依存しない剛体モデル（部位・関節・可動域）
           ├─ rig.to_mjcf → engine.MujocoEngine   ← MuJoCo の版上げはここだけ
           └─ （将来）rig.to_urdf → 他のエンジン
session.Session         : ここまでを組み合わせる。エンジンは EngineAdapter（spec の M2 契約）だけを通して使う
server.ws               : この文書の WebSocket の口
server.verify           : 画面なしの検証
```

エンジンを上げる・替えるときは、`verify.run {"suite": "quick"}`（またはコマンド版）が通ることを確かめます。

## 9. 目指す立ち位置と、2D・スマホへの道筋（2026-12-09 追記）

目指すのは **軽い物理シミュレーターで、自前の 3D・2D のキャラクターを動かす API** です（ユダさんのイメージ：魂ウェブの Digi-Fig）。今は PC 版、ゆくゆくはスマホ版。

### 9.1 この契約で守ること（フロントを作り直さないために）

- **メッセージは運び方に依存させない。** 今は WebSocket で運びますが、中身（§2 の JSON-RPC）はそのまま、スマホでは「同じ JSON を関数呼び出しで渡す」形に替えます（§9.3）。フロントは「要求を送る・返事と通知を受ける」部分を 1 か所にまとめておいてください。そこだけ差し替えればスマホに移れます。
- **2D も同じメッセージで扱う（予定、v0.2）。** `model.load` の `options.dims` に `2` を足し、ボーンは画面の平面（x 右・y 上）で回るだけ、`pose.frame.bones` の値は四元数の代わりに角度 [rad] 1 つ、にする案です。2D の物理は、すでにある平面のエンジン（`DummyEngine`、numpy だけで動く）を使えるので軽く作れます。
- **重い計算は既定にしない。** `check.braking` の `lookahead` や `verify.run` はボタンで呼ぶもの、毎フレームのものは `pose.frame` と L1 の判定だけ、という分け方を保ちます。

### 9.2 今の作りで、スマホへ持っていくときに障害になる点

| 今の作り | スマホでの問題 | 道筋 |
| --- | --- | --- |
| バックエンドが **Python の別プロセス**（Qt が子プロセスで起動） | iOS は別プロセスの起動ができない。Android も Python を同梱すると重い（数十 MB 以上） | 核を **ambac-cpp（C++ と C ABI）** に移し、アプリに直接組み込む。Python 版は「基準の実装・検証用」として PC に残す（パッケージ設計どおり） |
| **WebSocket**（localhost） | 同じアプリの中でソケットを開く意味がない（動くが無駄） | 9.3 の関数呼び出しに替える。メッセージは同じ |
| 物理エンジン **MuJoCo** | MuJoCo は C のライブラリで、Android・iOS 向けに自分でビルドすれば動く見込み（公式の配布はデスクトップ向けのみ）。ただしアプリの大きさと電池を食う | 3D は MuJoCo を残しつつ、「軽量モード」として自前の簡単なエンジン（平面・木構造の関節だけ）をエンジンの差し替え口に足す。2D はこちらだけで足りる |
| scipy（回転の計算） | Python 専用 | C++ 側では Eigen で同じ計算をし、golden の値（spec/golden）で結果を突き合わせる |

フロント側：Qt は Android・iOS にも出せるので、Qt で作る限りフロントの作り直しは要りません（スマホ向けのライセンス条件は Qt 側で確認が必要）。

### 9.3 スマホでの呼び出し方（案）

```c
// ambac-cpp に足す予定の C ABI（WebSocket と同じ JSON を運ぶだけ）
const char* ambac_call(const char* request_json);          // 返事の JSON
void ambac_set_notify(void (*cb)(const char* notify_json)); // pose.frame などの通知
void ambac_tick(double wall_seconds);                       // 画面の更新ごとに時間を進める
```

PC でも同じ C ABI を使えば、WebSocket は「PC で Python 版を動かすときの運び方」の 1 つになります。
