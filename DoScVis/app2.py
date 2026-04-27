from flask import Flask, jsonify, send_from_directory, request
from flask_cors import CORS
import pandas as pd
import numpy as np
import pickle
import time
from skimage.segmentation import slic
from mpl_toolkits.basemap import Basemap
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, fcluster, leaves_list
import tensorflow as tf
from tensorflow import image, reshape, shape, repeat
from sklearn.linear_model import LogisticRegression
from tensorflow.keras.layers import Input, Layer, MultiHeadAttention, LayerNormalization, Dropout, Dense, Conv2D, Lambda, Concatenate
from tensorflow.keras import Model
from tensorflow.nn import depth_to_space


app = Flask(__name__, static_folder='static')
CORS(app)

# ---------------------- CONFIG ----------------------
BBOX = dict(lon0=120.0, lon1=122.0, lat0=21.9, lat1=25.32)
N_SAMPLES = 400
SLIC_SEGMENTS = 6
SLIC_COMPACT = 0.6
TSNE_PERP = 35
RANDOM_STATE = 42

P_H, P_W = 70, 45
H, W = 14, 9
N_TOK, D = 126, 128

#==========Model(myencoder) starts here===============
# Define constants
batch_size = 64
xn, xm = 14, 9
vector_length = 126
scale = 5
topo_x, topo_y = 400, 240

# Initialize the model with a one-unit output layer
num_layers = 4
d_model = 128 # Dimension of embeddings
num_heads = 6  # Number of attention heads
dff = 128
channel = 4

topo_path = "sd_tw_elevation.npy"

wmse_gamma = 0.0
class wmse(tf.keras.losses.Loss):
    def __init__(self, wmse_gamma = wmse_gamma):
        super().__init__()
        self.gamma = wmse_gamma

    def call(self, y_true, y_pred):
        if y_true.shape[1]!=y_pred.shape[1] or y_true.shape[2]!=y_pred.shape[2]:
            y = tf.image.resize(y_true, [y_pred.shape[1],y_pred.shape[2]], method='bilinear')
        else:
            y = y_true
        se = tf.math.square(y_pred-y)
        wse = (1-self.gamma)*se + self.gamma*tf.math.multiply(se, y)
        wmse = tf.reduce_mean(wse)
        return wmse
    
# to get the training results
def GenLoadPaths():
  p2 = "weights/encoder_variables" 
  p3 = "weights/resolver_variables"
  return p2, p3
encoder_model_weights, resolver_model_weights = GenLoadPaths()

def SelfAttentionLayer(input, d_model, num_heads, dff, dropout_rate=0.2):
    # Multi-head self-attention
    x = MultiHeadAttention(num_heads=num_heads,
                           key_dim=d_model)(input, input, input)
    x = Dropout(dropout_rate)(x)
    out1 = LayerNormalization(epsilon=1e-6)(x + input)

    x = Dense(dff, activation='relu')(out1)
    x = Dense(d_model)(x)
    x = Dropout(dropout_rate)(x)
    x = LayerNormalization(epsilon=1e-6)(x + out1)
    return x

class TrainablePositionalEncoding(Layer):
    def __init__(self, max_length, d_model):
        super(TrainablePositionalEncoding, self).__init__()
        self.max_length = max_length
        self.d_model = d_model

        self.positional_encoding = self.add_weight(
            "positional_encoding",
            shape=(1, self.max_length, self.d_model),
            initializer="random_normal",
            trainable=True,
        )

    def call(self, inputs):
        input_shape = shape(inputs)
        batch_size, seq_length = input_shape[0], input_shape[1]

        # Slice positional encoding to match the input sequence length
        pos_encoding = self.positional_encoding[:, :seq_length, :]

        return inputs + pos_encoding

def GetTopology(topo_path, topo_x, topo_y, y_n, y_m, use_01=False, use_log1=False):
    topo = np.load(topo_path)
    topo = np.reshape(topo, (1, topo_x, topo_y,1))
    topo = image.resize(topo, [y_n, y_m], method=image.ResizeMethod.BICUBIC).numpy()
    topo = np.where(topo<0, 0, topo)
    if(use_log1):
        topo = np.log1p(topo)
    if(use_01):
        topo = (topo-np.min(topo))/(np.max(topo)-np.min(topo)) # 0 ~ 1
    return topo

topo = GetTopology(topo_path=topo_path,
                   topo_x=topo_x, topo_y=topo_y,
                   y_n=xn*scale, y_m=xm*scale,
                   use_log1=False, use_01=True)

def Encoder(num_layers, vector_length, channel, input_embed_size,
            d_model, dff, num_heads, xn, xm, dropout_rate=0.2):
    '''
        N: number of layers of self-attention modules.
        vector_length: flattened grid points.
        channel: number of climate variables.
        input_embed_size: size of input embedding, like word embedding size in Word2Vec.
        max_length: positional embedding size.
        d_model: dim of the embeddings throughout the model.
        dff: dim of dense feedforward layer.
        num_heads: number of heads of attention layer.
        xn, xm: 2D targe height and width.
    '''
    # vector length: flattened 2D data => 14x9 to 126
    # channel: number of multi-variable
    x = Input(shape = (vector_length, channel))

    x0 = x

    # input embedding
    x = Dense(input_embed_size)(x)

    # positional encoding
    x = TrainablePositionalEncoding(input_embed_size, d_model)(x)


    # Self-attention Layers
    for i in range(num_layers):
        x = SelfAttentionLayer(input=x, d_model=d_model,
                               num_heads=num_heads, dff=dff,
                               dropout_rate=dropout_rate)
    
    # Encoder output layer
    x = Dense(1)(x)
    x = reshape(x, [-1, xn, xm, 1]) # 2D

    return Model(inputs=x0, outputs=x)

def Resolver(xn, xm, channel, scale, topo):
    '''
        xn, xm: 2D targe height and width.
        channel: number of climate variables.
        scale: downscaling factor (image upscaling factor)
        topo: topology data
    '''
    x = Input(shape = (xn, xm, channel))
    x0 = x

    x = Conv2D(filters=scale**2, kernel_size=(3,3), padding='same', activation='relu')(x)
    x = Lambda(lambda x: depth_to_space(x, scale))(x) # subpixel
    x = Conv2D(filters=1, kernel_size=(3,3), padding='same', activation='relu')(x)
    if topo is not None:
        batch = shape(x)[0]
        topo = repeat(topo, batch, axis=0)
        x = Concatenate()([x, topo]) # concat with topology
    x = Conv2D(filters=32, kernel_size=(3,3), padding='same', activation='relu')(x)
    x = Conv2D(filters=64, kernel_size=(3,3), padding='same', activation='relu')(x)
    x = Conv2D(filters=1, kernel_size=(3,3), padding='same', activation='relu')(x)

    return Model(inputs=x0, outputs=x)



myencoder = Encoder(xn = xn, xm = xm, channel=channel,
                    num_layers=num_layers, d_model=d_model,
                    vector_length=vector_length,
                    num_heads=num_heads, dff=dff,
                    input_embed_size=d_model,  # Input vocabulary size matches vector_length
                    dropout_rate=0.2)

myresolver = Resolver(xn = xn, xm = xm, channel=1, 
                      scale=scale, topo=topo)

loss_object = wmse()
optimizer = tf.keras.optimizers.Adam(learning_rate=5e-5)  # encoder's
optimizer2 = tf.keras.optimizers.Adam(learning_rate=5e-5) # resolver's

myencoder.compile(optimizer=[optimizer], loss=loss_object)
myresolver.compile(optimizer=[optimizer2], loss=loss_object)

myencoder.load_weights(encoder_model_weights)
myresolver.load_weights(resolver_model_weights)

# ---------------------- DATA ------------------------
#  input_instance[sample_number, :, 0~3] as {"0": q, "1": t, "2":u, "3": v}
with open('EN_INPUT_CONCAT.pkl', 'rb') as pickle_file:
    EN_INPUT_CONCAT = pickle.load(pickle_file)

en_input_concat_df = pd.read_csv("en_input_concat_df.csv")
en_pred_df = pd.read_csv("en_pred_df.csv")
TEST_GT_DF   = pd.read_csv("test_gt_df.csv")
TEST_PRED_DF = pd.read_csv("test_pred_df_from_model.csv")

en_q_df = pd.read_csv("en_q_df.csv")
en_t_df = pd.read_csv("en_t_df.csv")
en_u_df = pd.read_csv("en_u_df.csv")
en_v_df = pd.read_csv("en_v_df.csv")

# multi_ha_1_df = pd.read_csv("multi_ha_1_df.csv")
# multi_ha_2_df = pd.read_csv("multi_ha_2_df.csv")
# multi_ha_3_df = pd.read_csv("multi_ha_3_df.csv")
# multi_ha_4_df = pd.read_csv("multi_ha_4_df.csv")

topo = np.load("sd_tw_elevation.npy").reshape(1, topo_x, topo_y, 1)
topo = tf.image.resize(topo, [P_H, P_W], method=tf.image.ResizeMethod.BICUBIC).numpy() # 70x45
topo = np.where(topo<0, 0, topo)
topo = (topo-np.min(topo))/(np.max(topo)-np.min(topo)) # 0 ~ 1
TOPO = np.squeeze(topo).astype(float)

mask_sd5km = np.load("mask_sd5km.npy")   # 70x45, 1 = land, 0 = sea
mask_sd5km = mask_sd5km.reshape(P_H, P_W).astype(np.uint8)
MASK_SD_BOOL = mask_sd5km.astype(bool)

date_info = np.load("dates.npy", allow_pickle=True)
DATES = [int(str(x).replace(".", "")) for x in date_info[:N_SAMPLES]]

# =================Functions=============================
def get_instance(idx: int) -> np.ndarray:
    x = np.array(en_input_concat_df.iloc[idx], dtype=np.float32)
    return x.reshape(H, W, 4)
    
def _to_numpy(a, dtype=None):
    """Coerce TF tensors / arrays / lists to a NumPy ndarray (optionally with dtype)."""
    if hasattr(a, "numpy"):  # tf.Tensor / tf.Variable
        a = a.numpy()
    a = np.asarray(a)
    if dtype is not None:
        a = a.astype(dtype, copy=False)
    return a

def _row_field(df: pd.DataFrame, inst_id: int) -> np.ndarray:
    """Return (P_H, P_W) float32 field for the given instance row."""
    arr = df.iloc[int(inst_id)].to_numpy(dtype=np.float32, copy=False)
    # If an index column slipped into CSV, drop first col
    if arr.size == P_H * P_W + 1:
        arr = arr[1:]
    field = arr.reshape(P_H, P_W)
    # Avoid NaNs/Infs silently
    field[~np.isfinite(field)] = 0.0
    return field

# --- Global min/max for histogram normalization (first N_SAMPLES rows only)
def _first_n_matrix(df, n):
    """Return float32 array of shape (n, H*W) from a dataframe that may
       have an accidental index column."""
    A = df.iloc[:n].to_numpy(dtype=np.float32, copy=False)
    if A.shape[1] == H * W + 1:  # drop stray index col if present
        A = A[:, 1:]
    return A

def _minmax_qt():
    Q = _first_n_matrix(en_q_df, N_SAMPLES)
    T = _first_n_matrix(en_t_df, N_SAMPLES)
    return (float(np.nanmin(Q)), float(np.nanmax(Q))), \
           (float(np.nanmin(T)), float(np.nanmax(T)))

def _minmax_ws_sec():
    U = _first_n_matrix(en_u_df, N_SAMPLES)
    V = _first_n_matrix(en_v_df, N_SAMPLES)

    WS  = np.sqrt(U*U + V*V)
    ws_min = float(np.nanmin(WS))
    ws_max = float(np.nanmax(WS))

    # Direction (0° = North, clockwise), robust to all quadrants
    SEC = (np.degrees(np.arctan2(U, V)) + 360.0) % 360.0
    # For normalization we lock the range to [0, 360]
    sec_min, sec_max = 0.0, 360.0
    return (ws_min, ws_max), (sec_min, sec_max)

def _minmax_preci_masked():
    """
    Compute min/max of TEST_PRED_DF over the first N_SAMPLES,
    but ONLY inside mask_sd5km == 1.
    """
    A = TEST_PRED_DF.iloc[:N_SAMPLES].to_numpy(dtype=np.float32, copy=False)
    # Drop stray index column if present
    if A.shape[1] == P_H * P_W + 1:
        A = A[:, 1:]
    A = A.reshape(N_SAMPLES, P_H, P_W)  # (N_SAMPLES, 70, 45)

    # Only values where mask_sd5km == 1
    vals = A[:, MASK_SD_BOOL]  # shape (N_SAMPLES, num_masked_pixels)

    preci_min = float(np.nanmin(vals))
    preci_max = float(np.nanmax(vals))
    return (preci_min, preci_max)

(Q_MM, T_MM) = _minmax_qt()
(WS_MM, SEC_MM) = _minmax_ws_sec()
PRECI_MM = _minmax_preci_masked()

NORM_STATS = {
    "q":   Q_MM,
    "t":   T_MM,
    "ws":  WS_MM,
    "sec": SEC_MM,
    "preci": PRECI_MM
}

REGION_PIXELS_TCAV = []
REGION_MASK_TCAV   = np.zeros((H, W), dtype=np.uint8)

def masked_rmse(pred, gt, mask):
    """
    pred, gt, mask: (70,45). mask>0 means included in RMSE.
    Returns float.
    """
    pred = np.asarray(pred, np.float32)
    gt   = np.asarray(gt,   np.float32)
    m    = (np.asarray(mask, np.float32) > 0).astype(np.float32)
    num  = float(m.sum())
    if num <= 0:
        return np.nan
    diff2 = (pred - gt) ** 2
    return float(np.sqrt((diff2 * m).sum() / num))


def masked_rmse_tf(pred_tf, gt_np, mask_np):
    """
    TF version for use inside GradientTape.
    pred_tf: (70,45) tf.Tensor
    gt_np, mask_np: numpy arrays (70,45)
    """
    gt   = tf.convert_to_tensor(gt_np,   dtype=tf.float32)
    mask = tf.convert_to_tensor(mask_np, dtype=tf.float32)
    mask = tf.where(mask > 0, 1.0, 0.0)
    diff2 = tf.square(pred_tf - gt)
    num   = tf.reduce_sum(mask)
    num   = tf.maximum(num, 1.0)
    return tf.sqrt(tf.reduce_sum(diff2 * mask) / num)

def rmse_values_for_region(mask14x9=None):
    """Return per-instance RMSE restricted to the REGION_MASK_TCAV (shape: (N_SAMPLES,))."""

    Hloc, Wloc = H, W
    ry, rx = P_H // Hloc, P_W // Wloc  # 5x upsample to 70x45

    # choose mask (default = current TCAV mask)
    m14 = np.asarray(mask14x9 if mask14x9 is not None else REGION_MASK_TCAV, dtype=np.uint8)
    m14 = m14.reshape(Hloc, Wloc)

    # load pred/gt (handle accidental index col)
    pred = TEST_PRED_DF.iloc[:N_SAMPLES].to_numpy(dtype=np.float32, copy=False)
    gt   = TEST_GT_DF.iloc[:N_SAMPLES].to_numpy(dtype=np.float32, copy=False)
    if pred.shape[1] == P_H * P_W + 1: pred = pred[:, 1:]
    if gt.shape[1]   == P_H * P_W + 1: gt   = gt[:, 1:]
    pred = pred.reshape(N_SAMPLES, P_H, P_W)
    gt   = gt.reshape(N_SAMPLES, P_H, P_W)

    err2 = (pred - gt) ** 2  # (N,70,45)

    # if mask empty → fallback to full-frame RMSE
    if int(m14.sum()) == 0:
        return np.sqrt(err2.reshape(N_SAMPLES, -1).mean(axis=1))

    m70 = np.repeat(np.repeat(m14, ry, axis=0), rx, axis=1).astype(np.float32)  # (70,45)
    w = (m70.reshape(-1) / max(1.0, m70.sum())).astype(np.float32)              # normalized weights

    # weighted mean of squared error over selected pixels → sqrt
    rmse = np.sqrt((err2.reshape(N_SAMPLES, -1) @ w).astype(np.float32))
    return rmse
# ------------------- COASTLINE ----------------------
def coastline_geojson(lon0, lon1, lat0, lat1, res='i'):
    m = Basemap(projection='cyl',
                llcrnrlon=lon0, urcrnrlon=lon1,
                llcrnrlat=lat0, urcrnrlat=lat1,
                resolution=res)
    lc = m.drawcoastlines(color='k', linewidth=1.0)
    features = []
    for path in lc.get_paths():
        verts = path.vertices
        lon_lat = [[float(x), float(y)] for (x, y) in verts
                   if (lon0 - 1e-9) <= x <= (lon1 + 1e-9) and (lat0 - 1e-9) <= y <= (lat1 + 1e-9)]
        if len(lon_lat) >= 2:
            features.append({"type":"Feature",
                             "geometry":{"type":"LineString","coordinates":lon_lat},
                             "properties":{}})
    return {"type":"FeatureCollection","features":features,
            "bbox":[lon0,lat0,lon1,lat1]}

COAST_GEOJSON = coastline_geojson(**BBOX, res='i')

# ------------------- SLIC / t-SNE -------------------
def slic_labels(
    X: np.ndarray,
    n_segments: int = SLIC_SEGMENTS,
    compactness: float = SLIC_COMPACT,
    mode: str = "all"
) -> np.ndarray:
    """
    Flexible SLIC over X (H,W,4).
    mode ∈ {'all','q','t','u','v'}.
      - 'all': SLIC on stacked, per-channel min–max normalized [q,t,u,v]
      - single channel: SLIC on that channel after min–max normalization
    All normalization happens here. No NaN ops are used.
    """
    X = np.asarray(X, dtype=np.float32)

    def norm01(a: np.ndarray) -> np.ndarray:
        a = a.astype(np.float32, copy=False)
        amin = float(a.min())
        amax = float(a.max())
        rng = amax - amin
        if rng <= 1e-12:
            return np.zeros_like(a, dtype=np.float32)
        return (a - amin) / (rng + 1e-12)

    m = (mode or "all").lower()
    if m in ("all", "all_channels"):
        # stack normalized channels → (H,W,4), multi-channel SLIC
        img = np.stack([norm01(X[..., i]) for i in (0, 1, 2, 3)], axis=-1)
        ch_axis = -1
    else:
        idx = {"q": 0, "t": 1, "u": 2, "v": 3}.get(m, 0)
        img = norm01(X[..., idx])  # (H,W)
        ch_axis = None

    labels = slic(
        img,
        n_segments=n_segments,
        compactness=compactness,
        channel_axis=ch_axis,
        slic_zero=True,
        enforce_connectivity=True,
        start_label=0,
    )
    return labels.astype(np.int32)

def slic_labels_output(
    Y70: np.ndarray,
    n_segments: int = SLIC_SEGMENTS,
    compactness: float = SLIC_COMPACT,
) -> np.ndarray:
    """
    SLIC over a single-channel 70x45 precipitation field.
    Does safe min–max normalization to [0,1] before SLIC.
    Returns int32 labels starting at 0.
    """
    Y = _to_numpy(Y70, np.float32)
    y_min, y_max = float(np.min(Y)), float(np.max(Y))
    rng = y_max - y_min
    if rng <= 1e-12:
        Yn = np.zeros_like(Y, dtype=np.float32)
    else:
        Yn = (Y - y_min) / (rng + 1e-12)

    # grayscale SLIC (no channel axis)

    L = slic(Yn, channel_axis=None,
                n_segments=n_segments,
                compactness=compactness,
                slic_zero=True,
                enforce_connectivity=True,
                start_label=0)

    return _to_numpy(L, np.int32)

def masked_flatten_descriptor(X: np.ndarray, L: np.ndarray) -> np.ndarray:
    # force NumPy
    Xs = _to_numpy(X, np.float32).copy()
    L  = _to_numpy(L, np.int32)                 # <-- make sure L is np.ndarray(int)

    # per-channel z-score (within this instance) to balance q/t/u/v
    for c in range(4):
        mu = float(Xs[..., c].mean())
        sd = float(Xs[..., c].std() + 1e-8)
        Xs[..., c] = (Xs[..., c] - mu) / sd

    H, W, C = Xs.shape
    K = int(L.max()) + 1
    desc = np.zeros((K, H * W * C), np.float32)

    for k in range(K):
        # ensure the equality is NumPy-based; result is a NumPy bool/float mask
        m = (np.asarray(L) == int(k)).astype(np.float32, copy=False)  # force NumPy equality
        masked = np.stack([Xs[..., c] * m for c in range(C)], axis=0)
        desc[k] = masked.reshape(-1)

    return desc  # (K, 14*9*4 = 504)

def safe_list(a):
    """Convert numpy array → plain list, replacing NaN/Inf with 0 to avoid JSON errors."""
    a = np.asarray(a)
    a = np.where(~np.isfinite(a), 0.0, a)
    return a.tolist()

SAMPLE_IDS = list(range(min(N_SAMPLES, len(en_input_concat_df))))

# ----------------Hierarchical clustering ------------
def _apply_merges(labels: np.ndarray, merges) -> np.ndarray:
    lab = labels.astype(np.int32).copy()
    if not merges: 
        return lab
    for pair in merges:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2: 
            continue
        a, b = int(pair[0]), int(pair[1])
        if a == b: 
            continue
        hi, lo = (a, b) if a > b else (b, a)
        lab[lab == hi] = lo
    # compact 1..k'
    uniq = np.unique(lab)
    remap = {old: i+1 for i, old in enumerate(uniq)}
    return np.array([remap[v] for v in lab], dtype=np.int32)

"""
step 1: train binary linear classifier to get CAV
step 2: compute Sc,k,l for per-instance
step 3: compute TCAV per-layer per-concept
"""
X_all = np.array(EN_INPUT_CONCAT[:N_SAMPLES], dtype=np.float32)[:, 0, :, :]  # (N, 126, 4)
Y_all = en_pred_df[:N_SAMPLES].values.reshape(N_SAMPLES, H, W).astype(np.float32) #(400,14,9)

# layer_actv = {
#     1: multi_ha_1_df[:N_SAMPLES].values.astype(np.float32).reshape(N_SAMPLES, N_TOK, D), # (N,126,128)
#     2: multi_ha_2_df[:N_SAMPLES].values.astype(np.float32).reshape(N_SAMPLES, N_TOK, D),
#     3: multi_ha_3_df[:N_SAMPLES].values.astype(np.float32).reshape(N_SAMPLES, N_TOK, D),
#     4: multi_ha_4_df[:N_SAMPLES].values.astype(np.float32).reshape(N_SAMPLES, N_TOK, D),
# }


# ====step 1: Train probe → CAV (binary logistic regression, concept vs negatives)=====
def pooled_activation_for_item(
    model,
    layer_name,
    inst: int,
    mask_flat,
    keep_var: int | None = None,
    pool_mode: str = "global",
) -> np.ndarray:
    """
    Return a D-dim vector for one (instance, segment) by:
      1) masking input tokens outside the segment to 0,
      2) (optionally) zeroing all but ONE variable channel inside the segment,
      3) forwarding through the model up to `layer_name`,
      4) pooling the layer output:

         pool_mode = "segment": mean over segment tokens only  (old behavior)
         pool_mode = "global" : mean over ALL tokens           (new option)

    keep_var:
      - None  → keep all 4 variables (q, t, u, v) inside the segment  (original behavior)
      - 0..3 → keep ONLY that channel inside the segment and zero the
               other 3 channels everywhere (segment + non-segment).
               (0=q, 1=t, 2=u, 3=v)
    """
    inst = int(inst)
    m = np.asarray(mask_flat, dtype=np.float32).reshape(N_TOK, 1)  # (126,1) in {0,1}
    if m.sum() <= 0:
        return np.zeros((D,), np.float32)  # safety

    # build masked input (126,4) -> (1,126,4)
    x = X_all[inst].astype(np.float32, copy=True)  # (126,4)

    # 1) zero outside the segment
    x *= m  # outside segment tokens become 0 for all variables

    # 2) optionally keep only ONE variable channel inside the segment
    #    (and everywhere else, but those are already 0 from x *= m)
    if keep_var is not None:
        keep_var = int(keep_var)
        for ch in range(x.shape[-1]):
            if ch != keep_var:
                x[:, ch] = 0.0

    xb = x[None, ...]  # (1,126,4)

    # 3) forward to get the layer activations (1,126,D)
    L = build_layer_io_model(model, layer_name)     # defined below in your file
    A, _ = L(xb, training=False)                    # A: (1,126,D)
    A = _to_numpy(A[0], np.float32)                 # (126,D)

    # 4) pooling
    pool_mode = (pool_mode or "global").lower()
    if pool_mode == "segment":
        # original behavior: mean only over segment tokens
        denom = float(m.sum())
        vec = (A * m).sum(axis=0) / max(1e-8, denom)
    else:
        # new behavior: mean over ALL tokens (segment-conditioned at input)
        vec = A.mean(axis=0)

    return vec.astype(np.float32, copy=False)

# 初始化五維快取空間
# 維度分別是: [Layer_ID][Var_Mode][Instance_ID][Segment_ID] -> Vector(D)
# 為了加速 indexing，最後通常會攤平成: [Layer_ID][Var_Mode] -> Matrix(Total_Segments, D)

def compute_all_segments_embeddings(inst_id, lid, v_mode):
    """
    Compute pooled segment embeddings for ONE instance at ONE layer.

    Returns
    -------
    pooled_vectors : np.ndarray
        Shape = (num_segments_for_this_instance, D)

    Important
    ---------
    The row order matches the order of segments in SEGMENT_CATALOG
    for this inst_id, so later np.vstack(...) stays aligned with
    SEGMENT_INDEX / cache row indexing.
    """

    global INTERMEDIATE_MODELS

    inst_id = int(inst_id)

    # 1) get / build intermediate model for this layer
    if lid not in INTERMEDIATE_MODELS:
        layer_name = LAYER_NAME_MAP[lid]
        INTERMEDIATE_MODELS[lid] = tf.keras.Model(
            inputs=myencoder.input,
            outputs=myencoder.get_layer(layer_name).output
        )

    intermediate_model = INTERMEDIATE_MODELS[lid]

    # 2) get original instance: (14, 9, 4)
    x = get_instance(inst_id).astype(np.float32, copy=True)

    # 3) variable masking for per-variable CAV
    #    v_mode = "all" or 0/1/2/3
    if v_mode != "all":
        keep_ch = int(v_mode)
        for ch in range(4):
            if ch != keep_ch:
                x[..., ch] = 0.0

    # 4) reshape to encoder input: (1, 126, 4)
    x_inp = x.reshape(1, H * W, 4).astype(np.float32)

    # 5) forward once through this layer
    activations = intermediate_model(x_inp, training=False)
    if hasattr(activations, "numpy"):
        activations = activations.numpy()

    # activations: (1, 126, D) -> (126, D)
    A = np.asarray(activations[0], dtype=np.float32)
    if A.ndim != 2 or A.shape[0] != N_TOK:
        raise ValueError(f"Unexpected activation shape: {A.shape}, expected ({N_TOK}, D)")

    # 6) get THIS instance's segments from the prebuilt catalog
    #    IMPORTANT: use catalog order, not re-run slic_labels here,
    #    otherwise row alignment with SEGMENT_INDEX may break.
    seg_items = [item for item in SEGMENT_CATALOG if int(item["inst"]) == inst_id]

    # sort by the global catalog row index to guarantee stable order
    seg_items.sort(key=lambda item: SEGMENT_INDEX[(int(item["inst"]), int(item["seg"]))])

    pooled = []
    for item in seg_items:
        mask_flat = np.asarray(item["mask_flat"], dtype=np.uint8).reshape(N_TOK).astype(bool)

        if not np.any(mask_flat):
            # safety: empty segment shouldn't happen, but keep shape consistent
            vec = np.zeros((A.shape[1],), dtype=np.float32)
        else:
            vec = A[mask_flat].mean(axis=0).astype(np.float32, copy=False)

        pooled.append(vec)

    if len(pooled) == 0:
        return np.zeros((0, A.shape[1]), dtype=np.float32)

    pooled_vectors = np.stack(pooled, axis=0).astype(np.float32, copy=False)
    return pooled_vectors

SEGMENT_CATALOG = []
SEGMENT_INDEX = {}

def build_segment_catalog(seg_mode="all"):
    global SEGMENT_CATALOG, SEGMENT_INDEX
    SEGMENT_CATALOG = []
    SEGMENT_INDEX = {}

    row_idx = 0
    for inst_id in range(N_SAMPLES):
        X = get_instance(inst_id).astype(np.float32)

        labels = slic_labels(
            X,
            n_segments=SLIC_SEGMENTS,
            compactness=SLIC_COMPACT,
            mode=seg_mode
        ).astype(np.int32)

        K = int(labels.max()) + 1

        for seg_id in range(K):
            segmask = (labels == seg_id)
            if not segmask.any():
                continue

            item = {
                "inst": int(inst_id),
                "seg": int(seg_id),
                "mask_flat": segmask.reshape(-1).astype(np.uint8)
            }
            SEGMENT_CATALOG.append(item)
            SEGMENT_INDEX[(int(inst_id), int(seg_id))] = row_idx
            row_idx += 1

    print(f"[CATALOG] total segments = {len(SEGMENT_CATALOG)}")


def initialize_embedding_cache():
    global SEG_EMB_CACHE

    total_segments = len(SEGMENT_CATALOG)
    if total_segments == 0:
        raise RuntimeError("SEGMENT_CATALOG 是空的，請先 build_segment_catalog()")

    SEG_EMB_CACHE = {}

    # 先測一次拿 D
    test_vec = compute_all_segments_embeddings(0, 1, "all")
    D_local = test_vec.shape[1]

    for lid in [1, 2, 3, 4]:
        SEG_EMB_CACHE[lid] = {}

        for v_mode in ["all", 0, 1, 2, 3]:
            big_matrix = np.empty((total_segments, D_local), dtype=np.float32)

            row_ptr = 0
            for inst_id in range(N_SAMPLES):
                pooled_vectors = compute_all_segments_embeddings(inst_id, lid, v_mode)  # (Ki, D)
                Ki = pooled_vectors.shape[0]

                big_matrix[row_ptr:row_ptr+Ki, :] = pooled_vectors
                row_ptr += Ki

            SEG_EMB_CACHE[lid][v_mode] = np.ascontiguousarray(big_matrix)

            print(f"[CACHE] lid={lid}, v_mode={v_mode}, shape={big_matrix.shape}")

    return SEG_EMB_CACHE

def make_cav_cache_key(layer_id, var_mode, pos_indices, neg_indices):
    pos_key = tuple(sorted(map(int, np.asarray(pos_indices).tolist())))
    neg_key = tuple(sorted(map(int, np.asarray(neg_indices).tolist())))
    return (int(layer_id), str(var_mode), pos_key, neg_key)

def train_probe_get_cav_fast(layer_id, var_mode, pos_indices, neg_indices, profile_stats=None):
    global SEG_EMB_CACHE, CAV_CACHE, PROFILE_LOG

    if SEG_EMB_CACHE is None:
        raise RuntimeError("SEG_EMB_CACHE 尚未初始化")

    pos_indices = np.asarray(pos_indices, dtype=np.int32)
    neg_indices = np.asarray(neg_indices, dtype=np.int32)

    if len(pos_indices) == 0 or len(neg_indices) == 0:
        raise ValueError("pos_indices / neg_indices 不能為空")

    cache_key = make_cav_cache_key(layer_id, var_mode, pos_indices, neg_indices)

    if cache_key in CAV_CACHE:
        PROFILE_LOG["cav_cache_hits"] += 1
        if profile_stats is not None:
            profile_stats["cav_cache_hits"] += 1

        print(f"[CAV CACHE] hit: layer={layer_id}, var_mode={var_mode}, pos={len(pos_indices)}, neg={len(neg_indices)}")
        return CAV_CACHE[cache_key]

    PROFILE_LOG["cav_cache_misses"] += 1
    if profile_stats is not None:
        profile_stats["cav_cache_misses"] += 1

    print(f"[CAV CACHE] miss: layer={layer_id}, var_mode={var_mode}, pos={len(pos_indices)}, neg={len(neg_indices)}")

    X_cache = SEG_EMB_CACHE[layer_id][var_mode]

    X_pos = X_cache[pos_indices]
    X_neg = X_cache[neg_indices]

    X = np.vstack([X_pos, X_neg]).astype(np.float32, copy=False)
    y = np.hstack([
        np.ones(len(X_pos), dtype=np.int32),
        np.zeros(len(X_neg), dtype=np.int32)
    ])

    clf = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        solver="liblinear"
    )

    t0 = time.perf_counter()
    clf.fit(X, y)
    dt = time.perf_counter() - t0

    PROFILE_LOG["cav_fit_calls"] += 1
    PROFILE_LOG["cav_fit_total_sec"] += dt

    if profile_stats is not None:
        profile_stats["cav_fit_calls"] += 1
        profile_stats["cav_fit_total_sec"] += dt

    print(f"[TIME][CAV_FIT] layer={layer_id}, var_mode={var_mode}, sec={dt:.4f}")

    cav = clf.coef_.ravel().astype(np.float32)
    cav /= (np.linalg.norm(cav) + 1e-12)

    CAV_CACHE[cache_key] = cav
    return cav

def layer_name_to_id(layer_name):
    for lid, lname in LAYER_NAME_MAP.items():
        if lname == layer_name:
            return lid
    raise ValueError(f"Unknown layer_name: {layer_name}")

def train_probe_get_cav(
    model,
    layer_name,
    pos_items,
    neg_items,
    kfold=3,
    pool_mode="global",
    keep_var=None,
    n_jobs=-1,
    profile_stats=None
):
    layer_id = layer_name_to_id(layer_name)
    var_mode = "all" if keep_var is None else int(keep_var)

    pos_indices = items_to_catalog_indices(pos_items, tag=f"{layer_name}-pos")
    neg_indices = items_to_catalog_indices(neg_items, tag=f"{layer_name}-neg")

    print(f"[CAV] layer={layer_name}, var_mode={var_mode}, pos={len(pos_indices)}, neg={len(neg_indices)}")

    if len(pos_indices) == 0 or len(neg_indices) == 0:
        raise ValueError(
            f"Need non-empty positives and negatives. "
            f"layer={layer_name}, var_mode={var_mode}, "
            f"pos_items={len(pos_items or [])}, neg_items={len(neg_items or [])}, "
            f"pos_idx={len(pos_indices)}, neg_idx={len(neg_indices)}"
        )

    cav = train_probe_get_cav_fast(
        layer_id=layer_id,
        var_mode=var_mode,
        pos_indices=pos_indices,
        neg_indices=neg_indices,
        profile_stats=profile_stats,
    )

    return cav, {}

def items_to_catalog_indices(items, tag=""):
    idxs = []
    missing = []

    for it in (items or []):
        inst = int(it.get("inst", -1))
        seg  = int(it.get("seg", -1))
        row_idx = SEGMENT_INDEX.get((inst, seg), None)
        if row_idx is not None:
            idxs.append(row_idx)
        else:
            missing.append((inst, seg))

    idxs = np.array(sorted(set(idxs)), dtype=np.int32)

    print(f"[IDX] {tag}: input_items={len(items or [])}, mapped={len(idxs)}, missing={len(missing)}")
    if missing[:10]:
        print(f"[IDX] {tag} first missing examples:", missing[:10])

    return idxs


def build_layer_io_model(model, layer_name):
    """Model that returns (layer_out, Y_pred) so we can backprop to layer_out."""
    layer_out = model.get_layer(layer_name).output          # (B,126,D)
    y_out = model.outputs[0]                                # (B,14,9) or (B,14,9,1)
    if len(y_out.shape) == 4 and y_out.shape[-1] == 1:
        y_out = tf.squeeze(y_out, axis=-1)                 # (B,14,9)
    return tf.keras.Model(model.inputs, [layer_out, y_out])

FULL_MODELS_TCAV = {}

def build_layer_io_full(layer_name: str):
    """
    Given a layer name in myencoder, build a Keras Model that maps
    encoder input (B,126,4) -> (A_l, Y70)

    A_l: activations at layer `layer_name`  (B,126,D)
    Y70: final precipitation prediction     (B,70,45)
    """
    if layer_name in FULL_MODELS_TCAV:
        return FULL_MODELS_TCAV[layer_name]

    x_in = myencoder.input                        # (None,126,4)
    A_l  = myencoder.get_layer(layer_name).output # (None,126,D)
    enc_out = myencoder.output                    # encoder's normal output

    # pass encoder output through resolver to get 70x45
    y = myresolver(enc_out, training=False)       # (None,70,45) or (None,70,45,1)
    if len(y.shape) == 4 and y.shape[-1] == 1:
        y = tf.squeeze(y, axis=-1)                # (None,70,45)

    model = tf.keras.Model(inputs=x_in, outputs=[A_l, y])
    FULL_MODELS_TCAV[layer_name] = model
    return model

def directional_rmse_grad_for_segment(layer_name: str,
                                      cav_vec: np.ndarray,
                                      seg: dict) -> float:
    """
    For ONE segment (one instance + 70×45 mask):

      S(x; C, ℓ) = (∇_{f_ℓ(x)} RMSE_seg) · v_C^ℓ

    where RMSE_seg is the RMSE of precipitation prediction restricted
    to the segment (mask70) for this instance.

    Returns the scalar directional derivative S (float).
    """
    inst = int(seg["inst"])
    mask70 = np.asarray(seg["mask70_flat"], np.float32).reshape(P_H, P_W)

    # model that outputs (A_l, y70)
    M = build_layer_io_full(layer_name)   # uses myencoder + myresolver

    # input (1,126,4)
    xb = X_all[inst:inst+1].astype(np.float32)  # encoder inputs

    # ground truth and mask as tensors
    gt70 = _row_field(TEST_GT_DF, inst)         # (70,45)
    gt70_tf  = tf.convert_to_tensor(gt70[None, ...], dtype=tf.float32)   # (1,70,45)
    mask70_tf = tf.convert_to_tensor(mask70[None, ...], dtype=tf.float32)

    cav_vec = np.asarray(cav_vec, np.float32).reshape(-1)

    with tf.GradientTape() as tape:
        A_l, y70 = M(xb, training=False)        # A_l: (1,126,D), y70: (1,70,45)
        tape.watch(A_l)

        # masked RMSE over this segment
        diff = (y70 - gt70_tf) * mask70_tf      # (1,70,45)
        mse  = tf.reduce_sum(tf.square(diff)) / (tf.reduce_sum(mask70_tf) + 1e-8)
        rmse = tf.sqrt(mse + 1e-8)

    grads_A = tape.gradient(rmse, A_l)
    if grads_A is None:
        return 0.0

    grads_A = grads_A.numpy()           # (1,126,D)
    grads_pool = grads_A.mean(axis=1)   # (1,D) pool over tokens to match CAV

    g = grads_pool.reshape(-1)          # (D,)
    return float(np.dot(g, cav_vec))    # scalar S

def rmse_grad_wrt_layer_for_segment(layer_model, seg: dict) -> np.ndarray:
    """
    For one segment (instance + 70x45 mask), compute

        g(x; ℓ) = ∇_{f_ℓ(x)} RMSE_seg(x)

    where RMSE_seg is the RMSE of precipitation restricted to this segment.

    Returns a (D,) numpy array, pooled over tokens to match the CAV space.
    """
    inst = int(seg["inst"])
    mask70 = np.asarray(seg["mask70_flat"], np.float32).reshape(P_H, P_W)

    # encoder input (1,126,4)
    xb = X_all[inst:inst+1].astype(np.float32)

    # ground truth and mask
    gt70 = _row_field(TEST_GT_DF, inst)  # (70,45)
    gt70_tf  = tf.convert_to_tensor(gt70[None, ...], dtype=tf.float32)    # (1,70,45)
    mask70_tf = tf.convert_to_tensor(mask70[None, ...], dtype=tf.float32) # (1,70,45)

    with tf.GradientTape() as tape:
        A_l, y70 = layer_model(xb, training=False)   # A_l: (1,126,D), y70: (1,70,45)
        tape.watch(A_l)

        diff = (y70 - gt70_tf) * mask70_tf          # (1,70,45)
        mse  = tf.reduce_sum(tf.square(diff)) / (tf.reduce_sum(mask70_tf) + 1e-8)
        rmse = tf.sqrt(mse + 1e-8)

    grads_A = tape.gradient(rmse, A_l)              # (1,126,D)
    if grads_A is None:
        return np.zeros((D,), np.float32)

    grads_A = grads_A.numpy()                       # (1,126,D)
    grads_pool = grads_A.mean(axis=1)               # (1,D) mean over tokens
    g = grads_pool.reshape(-1).astype(np.float32, copy=False)
    return g

def rmse_grad_wrt_layer_batch(layer_model, seg_list: list[dict]) -> np.ndarray:
    """
    Batched version of rmse_grad_wrt_layer_for_segment.

    For a list of segments (each with keys "inst" and "mask70_flat"), compute

        g_i(x; ℓ) = ∇_{f_ℓ(x)} RMSE_seg_i(x)

    for each segment i, and return an array of shape (n_segments, D),
    pooled over tokens exactly like rmse_grad_wrt_layer_for_segment.

    We group segments by instance and reuse the forward pass A_l,y70 for
    all segments of that instance. That is where the speedup comes from.
    """
    n = len(seg_list)
    if n == 0:
        return np.zeros((0, D), np.float32)

    # Output: one gradient vector (D,) per segment
    grads_all = np.zeros((n, D), np.float32)

    # Group segments by instance id so we can reuse the forward pass
    from collections import defaultdict
    inst_to_items: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    for idx, seg in enumerate(seg_list):
        inst = int(seg.get("inst", -1))
        if inst < 0:
            continue
        inst_to_items[inst].append((idx, seg))

    for inst, idx_segs in inst_to_items.items():
        if not idx_segs:
            continue

        # encoder input (1,126,4)
        xb = X_all[inst:inst+1].astype(np.float32)

        # ground truth
        gt70 = _row_field(TEST_GT_DF, inst)  # (70,45)
        gt70_tf = tf.convert_to_tensor(gt70[None, ...], dtype=tf.float32)  # (1,70,45)

        # One forward pass per instance per layer; reuse A_l, y70 for all its segments
        with tf.GradientTape(persistent=True) as tape:
            A_l, y70 = layer_model(xb, training=False)   # A_l: (1,126,D), y70: (1,70,45)
            tape.watch(A_l)

            for out_idx, seg in idx_segs:
                mask70 = np.asarray(seg["mask70_flat"], np.float32).reshape(P_H, P_W)
                mask70_tf = tf.convert_to_tensor(mask70[None, ...], dtype=tf.float32)  # (1,70,45)

                diff = (y70 - gt70_tf) * mask70_tf          # (1,70,45)
                mse  = tf.reduce_sum(tf.square(diff)) / (tf.reduce_sum(mask70_tf) + 1e-8)
                rmse = tf.sqrt(mse + 1e-8)

                grads_A = tape.gradient(rmse, A_l)          # (1,126,D)
                if grads_A is None:
                    grads_all[out_idx, :] = 0.0
                else:
                    # mean over tokens → (1,D)
                    grads_pool = tf.reduce_mean(grads_A, axis=1)   # (1,D)
                    g = grads_pool.numpy().reshape(-1).astype(np.float32, copy=False)
                    grads_all[out_idx, :] = g

        # free the tape’s graph
        del tape

    return grads_all

# -------------------- ROUTES ------------------------
@app.route('/')
def serve_index():
    return send_from_directory('.', 'index.html')

@app.route('/<path:filename>')
def serve_static(filename):
    return send_from_directory('.', filename)

@app.route("/coastline")
def get_coastline():
    return jsonify(COAST_GEOJSON)

@app.post("/segments")
def segments_alias():
    body = request.get_json(force=True, silent=True) or {}
    mode = (body.get("mode") or "all").lower()

    region_pixels_list = body.get("region_pixels", body.get("pixels", []))
    region_pixels = set(int(i) for i in region_pixels_list)

    sample_ids = body.get("samples") or SAMPLE_IDS

    cut_h  = float(body.get("cut") or 0.0)          # 0 => auto by k
    merges = body.get("merges") or []               # list of [a,b] at current layer

    out = {"segments": []}
    ry, rx = P_H // H, P_W // W  # = 5, 5 (perfect upscale)

    feats = []  # (out_index, feature_vector)

    for inst_id in sample_ids:
        try:
            X = np.array(en_input_concat_df.iloc[int(inst_id)], dtype=np.float32).reshape(14, 9, 4)
        except Exception:
            continue

        # segmentation labels based on segMode
        labels = slic_labels(X, n_segments=SLIC_SEGMENTS, compactness=SLIC_COMPACT, mode=mode)
        labels = np.asarray(labels, dtype=np.int32) 
        K = int(labels.max()) + 1

        desc_mat = masked_flatten_descriptor(X, labels)

        # build lasso mask on 14x9
        lassomask = np.zeros((H, W), dtype=bool)
        for k in region_pixels:
            r, c = divmod(int(k), W)
            if 0 <= r < H and 0 <= c < W:
                lassomask[r, c] = True

        # --- RMSE: compute once per instance on 70x45 ---
        gt   = _row_field(TEST_GT_DF,   inst_id)
        pred = _row_field(TEST_PRED_DF, inst_id)
        err2 = (pred - gt) ** 2  # (70,45)

        lasso_area = max(1, int(lassomask.sum()))

        for seg_id in range(K):
            segmask_14x9 = np.asarray(labels == int(seg_id), dtype=bool)

            if not segmask_14x9.any():
                continue

            overlap_cnt = int(np.logical_and(segmask_14x9, lassomask).sum())
            overlap = overlap_cnt / lasso_area
            if overlap <= 0.50:
                continue

            # --- RMSE for THIS segment: upscale mask to 70x45 (nearest) ---
            segmask_70x45 = np.repeat(np.repeat(segmask_14x9.astype(np.uint8), ry, axis=0), rx, axis=1)
            m = segmask_70x45.astype(bool)

            if not m.any():
                rmse = 0.0
            else:
                rmse = float(np.sqrt(err2[m].mean()))

            date_val = None
            ii = int(inst_id)
            if 0 <= ii < len(DATES):
                date_val = int(DATES[ii])  # yyyymmdd

            q14 = X[..., 0].astype(np.float32, copy=False)
            t14 = X[..., 1].astype(np.float32, copy=False)
            u14 = X[..., 2].astype(np.float32, copy=False)
            v14 = X[..., 3].astype(np.float32, copy=False)
            ws14  = np.sqrt(u14*u14 + v14*v14).astype(np.float32, copy=False)
            sec14 = (np.degrees(np.arctan2(u14, v14)) + 360.0) % 360.0

            seg_obj = {
                "sid":  f"{int(inst_id)}:{int(seg_id)}",
                "inst":  int(inst_id), "id_inst": int(inst_id),
                "seg":   int(seg_id), "id_seg": int(seg_id),
                "mask":  safe_list(segmask_14x9.astype(np.uint8)),
                "q":     safe_list(q14),
                "t":     safe_list(t14),
                "u":     safe_list(u14),
                "v":     safe_list(v14),
                "ws":   safe_list(ws14),
                "sec":  safe_list(sec14),
                "rmse":  rmse,
                "date":  date_val,
            }
            out["segments"].append(seg_obj)

            # collect features for t-SNE ordering
            feats.append((len(out["segments"]) - 1, 
                          desc_mat[seg_id].astype(np.float32, copy=False)))

    # --- assign tsne_order over the returned set ---
    if feats:
        idxs, Xfeat = zip(*feats)
        Xfeat = np.vstack(Xfeat)
        order = None
        if TSNE is not None and len(Xfeat) >= 3:
            perpl = max(2, min(TSNE_PERP, (len(Xfeat) - 1) // 3))
            Z = TSNE(n_components=2, perplexity=perpl, learning_rate="auto",
                     init="pca", random_state=RANDOM_STATE).fit_transform(Xfeat)
            order = np.lexsort((Z[:, 1], Z[:, 0])) # sortby x-coord, if ties -> y-coord
        else:
            # fallback: keep current (stable) append order
            order = np.arange(len(idxs))

        # write ranks into segment objects
        for rank, local_i in enumerate(order):
            seg_idx = idxs[int(local_i)]
            out["segments"][seg_idx]["tsne_order"] = int(rank)

        # --- hierarchical clustering over same Xfeat ---
        n = len(Xfeat)
        if n >= 2:
            L = linkage(Xfeat, method="ward")
            if cut_h > 0:
                labels = fcluster(L, t=cut_h, criterion="distance").astype(int)
            else:
                k_eff = max(2, min(n, max(2, int(round(n**0.5)))))
                labels = fcluster(L, t=k_eff, criterion="maxclust").astype(int)
            labels = _apply_merges(labels, merges)
            for j, seg_idx in enumerate(idxs):
                out["segments"][seg_idx]["cluster"] = int(labels[j])

            out["hc"] = {
                "Z": L.tolist(),
                "leaves": leaves_list(L).astype(int).tolist(),
                "height_max": float(L[:, 2].max())
            }

    return jsonify(out)

@app.get("/norms")
def norms():
    qmin, qmax = NORM_STATS["q"]
    tmin, tmax = NORM_STATS["t"]
    wsmin, wsmax   = NORM_STATS["ws"]
    secmin, secmax = NORM_STATS["sec"]
    precimin, precimax = NORM_STATS["preci"]
    return jsonify({
        "q":   {"min": qmin,  "max": qmax},
        "t":   {"min": tmin,  "max": tmax},
        "ws":  {"min": wsmin, "max": wsmax},
        "sec": {"min": secmin,"max": secmax},
        "preci": {"min": precimin,"max": precimax},
    })

@app.get("/tcav_base")
def tcav_base():
    """
    mode=topology:
        returns sd_tw_elevation.npy (70x45)
    mode=error:
        use the first N_SAMPLES instances (e.g., 400) and return
        mean(|pred-gt|) across those instances (70x45)
    """
    mode = (request.args.get("mode") or "topology").lower()

    if mode == "error":

        acc = np.zeros((P_H, P_W), np.float32)
        for i in range(N_SAMPLES):
            gt   = _row_field(TEST_GT_DF,   i)
            pred = _row_field(TEST_PRED_DF, i)
            acc += np.abs(pred - gt)
        base = acc / float(N_SAMPLES)
    else:
        base = TOPO

    base = np.where(~np.isfinite(base), 0.0, base).astype(np.float32)
    return jsonify({"value": base.tolist()})

@app.post("/segments_pred")
def segments_pred():
    """
    TCAV Summary segmentation:
      1) Build 70x45 lasso mask from pixel indices.
      2) For inst_id in 0..N_SAMPLES-1:
           - SLIC over TEST_PRED_DF[inst_id] (70x45, single-channel).
           - For each segment label:
               * keep if overlap(lasso ∩ seg)/|lasso| >= 0.5
               * rmse = sqrt(mean((pred-gt)^2) over seg pixels)
               * 'segment value' feature = pred inside seg, 0 outside (70x45) → flatten(3150)
      3) Run t-SNE on feature matrix to get a stable order (tsne_order).
      4) Run Ward clustering on the same features; respect distance cut `cut` if provided.
      5) Return segments + hc.
    """
    j = request.get_json(force=True) or {}
    pix70 = j.get("pixels", []) or []
    cut_h = float(j.get("cut") or 0.0)

    # ---- 70x45 lasso mask ----
    m70 = np.zeros((P_H, P_W), np.uint8)
    for k in pix70:
        r, c = divmod(int(k), P_W)
        if 0 <= r < P_H and 0 <= c < P_W:
            m70[r, c] = 1
    m70_bool = m70.astype(bool)
    lasso_area = max(1, int(m70_bool.sum()))

    segs_out = []
    feat_vecs = []   # list of (seg_index_in_segs_out, 3150-dim vector)

    # ---- per-instance loop ----
    for inst_id in range(N_SAMPLES):
        pred = _row_field(TEST_PRED_DF, inst_id)  # (70,45) float32
        gt   = _row_field(TEST_GT_DF,   inst_id)  # (70,45) float32
        err2 = (pred - gt) ** 2

        # SLIC (robust grayscale with safe min–max inside helper)
        # labels = slic_labels_output(pred, n_segments=SLIC_SEGMENTS, compactness=SLIC_COMPACT)
        labels = slic_labels_output(pred, n_segments=SLIC_SEGMENTS, compactness=1.2)
        K = int(labels.max()) + 1

        # optional date
        date_val = None
        ii = int(inst_id)
        if 0 <= ii < len(DATES):
            try:
                date_val = int(DATES[ii])  # yyyymmdd
            except Exception:
                date_val = None

        for seg_id in range(K):
            segmask = (labels == seg_id)
            area = int(segmask.sum())
            if area == 0:
                continue

            # overlap wrt lasso area (not segment area), as requested
            overlap = int((segmask & m70_bool).sum()) / float(lasso_area)
            if overlap < 0.50:
                continue

            # segment RMSE on 70x45
            rmse = float(np.sqrt(err2[segmask].mean()))

            # segment value feature: pred inside seg, 0 outside (70x45) → flatten 3150
            seg_field = np.where(segmask, pred, 0.0).astype(np.float32, copy=False)
            feat = seg_field.reshape(-1)  # (3150,)

            # append segment
            segs_out.append({
                "sid":  f"{inst_id}:{seg_id}",
                "inst": int(inst_id),
                "seg":  int(seg_id),
                "mask": safe_list(segmask.astype(np.uint8)),  # 70x45
                "pred": safe_list(pred),                      # 70x45 field (for Blues colormap in tiles)
                "rmse": rmse,
                "date": date_val
            })
            feat_vecs.append((len(segs_out) - 1, feat))

    out = {"segments": segs_out}

    # ---- t-SNE ordering + Ward clustering on segment value features ----
    if feat_vecs:
        idxs, X = zip(*feat_vecs)
        X = np.vstack(X).astype(np.float32)   # (n_segments, 3150)

        # t-SNE (compact order for tiles). Use a safe perplexity given the sample size.
        order = None
        try:
            if TSNE is not None and X.shape[0] >= 3:
                perpl = max(2, min(TSNE_PERP, (X.shape[0] - 1) // 3))
                Z = TSNE(n_components=2,
                         perplexity=perpl,
                         learning_rate="auto",
                         init="pca",
                         random_state=RANDOM_STATE).fit_transform(X)
                order = np.lexsort((Z[:, 1], Z[:, 0]))  # sort by x then y
            else:
                order = np.arange(X.shape[0])
        except Exception:
            order = np.arange(X.shape[0])

        # write tsne_order back into segments
        for rank, local_i in enumerate(order):
            seg_idx = idxs[int(local_i)]
            out["segments"][seg_idx]["tsne_order"] = int(rank)

        # (recommended) z-score before Ward so all pixels contribute uniformly
        X_mean = X.mean(axis=0, keepdims=True)
        X_std  = X.std(axis=0, keepdims=True)
        Xz = (X - X_mean) / (X_std + 1e-6)

        if Xz.shape[0] >= 2:
            L = linkage(Xz, method="ward")
            # honor explicit distance cut if provided
            if cut_h > 0:
                lbls = fcluster(L, t=cut_h, criterion="distance").astype(int)
            else:
                k_eff = max(2, int(round(len(Xz) ** 0.5)))
                lbls = fcluster(L, t=k_eff, criterion="maxclust").astype(int)

            for j, seg_idx in enumerate(idxs):
                out["segments"][seg_idx]["cluster"] = int(lbls[j])

            out["hc"] = {
                "Z": L.tolist(),
                "leaves": leaves_list(L).astype(int).tolist(),
                "height_max": float(L[:, 2].max())
            }

    return jsonify(out)




import threading, uuid

# Simple in-memory job store (OK for dev / demo)
tcav_jobs = {}   # job_id -> {"status": "running|done|error", "result": ..., "error": ...}
tcav_lock = threading.Lock()  # optional: ensure only one TCAV runs at a time

LAYER_NAME_MAP = {
    1: "multi_head_attention",
    2: "multi_head_attention_1",
    3: "multi_head_attention_2",
    4: "multi_head_attention_3",
}

INTERMEDIATE_MODELS = {}

SEG_EMB_CACHE = None
SEGMENT_CACHE_MODE = None

GRADS_CACHE = {}
PCA_CACHE = {}
PCA_SEGMENTS_CACHE = {}
CAV_CACHE = {}

PROFILE_LOG = {
    "compute_tcav_calls": 0,
    "compute_tcav_total_sec": 0.0,

    "cav_fit_calls": 0,
    "cav_fit_total_sec": 0.0,
    "cav_cache_hits": 0,
    "cav_cache_misses": 0,

    "grad_build_calls": 0,
    "grad_build_total_sec": 0.0,
    "grad_cache_hits": 0,
    "grad_cache_misses": 0,
}

def new_profile_stats():
    return {
        "compute_tcav_total_sec": 0.0,

        "cav_fit_calls": 0,
        "cav_fit_total_sec": 0.0,
        "cav_cache_hits": 0,
        "cav_cache_misses": 0,

        "grad_build_calls": 0,
        "grad_build_total_sec": 0.0,
        "grad_cache_hits": 0,
        "grad_cache_misses": 0,
    }

def make_pred_cohort_key(seg_items):
    keys = []
    for s in (seg_items or []):
        inst = int(s.get("inst", -1))
        mask = tuple(np.asarray(s.get("mask70_flat", []), dtype=np.uint8).tolist())
        keys.append((inst, mask))
    return hash(tuple(keys))

def make_pca_cache_key(seg_mode):
    return str(seg_mode)

def build_pca_cache_for_mode(seg_mode):
    """
    Build PCA basis + point coordinates from cached segment embeddings.

    Depends only on:
      - seg_mode
      - SEG_EMB_CACHE
      - SEGMENT_INDEX

    Does NOT depend on:
      - current concept A/B/C
      - current prediction cohort
    """
    global PCA_CACHE, SEG_EMB_CACHE, SEGMENT_INDEX

    pca_key = make_pca_cache_key(seg_mode)

    if pca_key in PCA_CACHE:
        print(f"[PCA CACHE] hit: seg_mode={seg_mode}")
        return PCA_CACHE[pca_key]

    if SEG_EMB_CACHE is None:
        raise RuntimeError("SEG_EMB_CACHE 尚未初始化，無法建立 PCA cache")

    if not SEGMENT_INDEX:
        raise RuntimeError("SEGMENT_INDEX 為空，無法建立 PCA cache")

    print(f"[PCA CACHE] miss: building for seg_mode={seg_mode}")

    out = {}

    # 依照全域 row index 排序，確保 row_idx 對齊 SEG_EMB_CACHE
    seg_rows = sorted(SEGMENT_INDEX.items(), key=lambda kv: kv[1])
    # seg_rows: [ ((inst, seg), row_idx), ... ]

    for layer_id in sorted(LAYER_NAME_MAP.keys()):
        X_all_segments = SEG_EMB_CACHE[layer_id]["all"]   # shape: (Total_Segments, D)

        if X_all_segments is None or len(X_all_segments) == 0:
            out[str(layer_id)] = {
                "points_base": [],
                "components": np.zeros((2, D), np.float32),
                "explained": [0.0, 0.0],
            }
            continue

        if len(X_all_segments) >= 2:
            pca_model = PCA(n_components=2, random_state=RANDOM_STATE)
            XY = pca_model.fit_transform(X_all_segments.astype(np.float32))   # (N,2)
            comps = pca_model.components_.astype(np.float32)                  # (2,D)
            explained = [float(v) for v in pca_model.explained_variance_ratio_[:2]]
        else:
            XY = np.zeros((len(X_all_segments), 2), np.float32)
            comps = np.zeros((2, X_all_segments.shape[1]), np.float32)
            explained = [0.0, 0.0]

        points_base = []
        for (inst, seg), row_idx in seg_rows:
            points_base.append({
                "pc1": float(XY[row_idx, 0]),
                "pc2": float(XY[row_idx, 1]),
                "inst": int(inst),
                "seg": int(seg),
            })

        out[str(layer_id)] = {
            "points_base": points_base,
            "components": comps,
            "explained": explained,
        }

        print(f"[PCA CACHE] layer={layer_id}, n_points={len(points_base)}")

    PCA_CACHE[pca_key] = out
    return out

def compute_tcav(j):
    global SEG_EMB_CACHE, SEGMENT_CACHE_MODE, PROFILE_LOG

    profile_stats = new_profile_stats()
    compute_t0 = time.perf_counter()

    seg_mode = (j.get("seg_mode") or "all").lower()

    if SEG_EMB_CACHE is None or SEGMENT_CACHE_MODE != seg_mode:
        print(f"[TCAV] rebuilding catalog/cache for seg_mode={seg_mode}")
        build_segment_catalog(seg_mode=seg_mode)
        SEG_EMB_CACHE = initialize_embedding_cache()
        SEGMENT_CACHE_MODE = seg_mode
    else:
        print(f"[TCAV] reusing segment embedding cache for seg_mode={seg_mode}")

    A_items = j.get("A", []) or []
    B_items = j.get("B", []) or []
    C_items = j.get("C", []) or []
    seg_items = j.get("segments_pred", []) or []

    if not seg_items:
        raise ValueError("No TCAV segments provided")

    layers = sorted(LAYER_NAME_MAP.keys())
    triples = [
        ("A", A_items, B_items + C_items),
        ("B", B_items, A_items + C_items),
        ("C", C_items, A_items + B_items),
    ]

    VAR_NAMES = ["q", "t", "u", "v"]
    results_all = []
    results_per_var = []

    n_total = len(seg_items)
    cav_cache = {}

    # ---------- Prebuild per-layer encoder+resolver models ----------
    layer_models = {
        layer_id: build_layer_io_full(LAYER_NAME_MAP[layer_id])
        for layer_id in layers
    }

    # ---------- Reuse / build gradients g(x;ℓ) for current prediction cohort ----------
    pred_key = make_pred_cohort_key(seg_items)

    if pred_key not in GRADS_CACHE:
        PROFILE_LOG["grad_cache_misses"] += 1
        profile_stats["grad_cache_misses"] += 1

        print("[TCAV] building gradient cache...")
        grads_by_layer = {}

        grad_block_t0 = time.perf_counter()

        for layer_id in layers:
            model_l = layer_models[layer_id]

            t0 = time.perf_counter()
            grads = rmse_grad_wrt_layer_batch(model_l, seg_items)
            dt = time.perf_counter() - t0

            grads_by_layer[layer_id] = grads
            print(f"[GRAD CACHE] layer={layer_id}, shape={grads.shape}, sec={dt:.4f}")

        grad_block_dt = time.perf_counter() - grad_block_t0

        PROFILE_LOG["grad_build_calls"] += 1
        PROFILE_LOG["grad_build_total_sec"] += grad_block_dt

        profile_stats["grad_build_calls"] += 1
        profile_stats["grad_build_total_sec"] += grad_block_dt

        print(f"[TIME][GRAD_BUILD_TOTAL] sec={grad_block_dt:.4f}")

        GRADS_CACHE[pred_key] = grads_by_layer
    else:
        PROFILE_LOG["grad_cache_hits"] += 1
        profile_stats["grad_cache_hits"] += 1

        print("[TCAV] reusing gradient cache")
        grads_by_layer = GRADS_CACHE[pred_key]

    pca_cache = build_pca_cache_for_mode(seg_mode)

    # ---------------- Part 1: all variables ----------------
    for concept, pos_items, neg_items in triples:
        if not pos_items or not neg_items:
            continue

        for layer_id in layers:
            layer_name = LAYER_NAME_MAP[layer_id]

            cav_all, _ = train_probe_get_cav(
                myencoder,
                layer_name,
                pos_items=pos_items,
                neg_items=neg_items,
                kfold=3,
                pool_mode="global",
                keep_var=None,
                profile_stats=profile_stats,
            )
            cav_all = np.asarray(cav_all, np.float32).reshape(-1)
            cav_cache[(concept, int(layer_id))] = cav_all.copy()

            G = grads_by_layer[layer_id]
            dots = G @ cav_all
            n_pos = int(np.sum(dots < 0.0))
            value = float(n_pos) / max(1, n_total)

            results_all.append({
                "concept": concept,
                "layer": int(layer_id),
                "n_pos": int(n_pos),
                "n_total": int(n_total),
                "value": value,
            })

    # ---------------- Part 2: per-variable (q,t,u,v) ----------------
    for concept, pos_items, neg_items in triples:
        if not pos_items or not neg_items:
            continue

        for layer_id in layers:
            layer_name = LAYER_NAME_MAP[layer_id]

            for var_idx, var_name in enumerate(VAR_NAMES):
                cav_var, _ = train_probe_get_cav(
                    myencoder,
                    layer_name,
                    pos_items=pos_items,
                    neg_items=neg_items,
                    kfold=3,
                    pool_mode="global",
                    keep_var=var_idx,
                    profile_stats=profile_stats,
                )
                cav_var = np.asarray(cav_var, np.float32).reshape(-1)

                G = grads_by_layer[layer_id]
                dots = G @ cav_var
                n_pos_var = int(np.sum(dots < 0.0))
                value_var = float(n_pos_var) / max(1, n_total)

                results_per_var.append({
                    "concept": concept,
                    "layer": int(layer_id),
                    "var": var_name,
                    "n_pos": int(n_pos_var),
                    "n_total": int(n_total),
                    "value": value_var,
                })

    # ---------------- Part 3: PCA scatter ----------------
    setA = {(int(it.get("inst", -1)), int(it.get("seg", -1))) for it in (A_items or [])}
    setB = {(int(it.get("inst", -1)), int(it.get("seg", -1))) for it in (B_items or [])}
    setC = {(int(it.get("inst", -1)), int(it.get("seg", -1))) for it in (C_items or [])}

    pca_by_layer = {}

    for layer_id in sorted(LAYER_NAME_MAP.keys()):
        base = pca_cache[str(layer_id)]
        comps = np.asarray(base["components"], np.float32)
        explained = list(base["explained"])

        points = []
        for p in base["points_base"]:
            inst = int(p["inst"])
            seg = int(p["seg"])

            if (inst, seg) in setA:
                concept = "A"
            elif (inst, seg) in setB:
                concept = "B"
            elif (inst, seg) in setC:
                concept = "C"
            else:
                concept = "non"

            points.append({
                "pc1": float(p["pc1"]),
                "pc2": float(p["pc2"]),
                "concept": concept,
                "inst": inst,
                "seg": seg,
            })

        cavs_proj = []
        for cname in ["A", "B", "C"]:
            cav_vec = cav_cache.get((cname, int(layer_id)))
            if cav_vec is None:
                continue

            cav_vec = np.asarray(cav_vec, np.float32).reshape(-1)
            dx = float(np.dot(comps[0], cav_vec))
            dy = float(np.dot(comps[1], cav_vec))
            cavs_proj.append({
                "concept": cname,
                "dx": dx,
                "dy": dy
            })

        pca_by_layer[str(layer_id)] = {
            "points": points,
            "cavs": cavs_proj,
            "explained": explained
        }

        print(f"[TCAV] PCA layer {layer_id}: {len(points)} points")

    total_dt = time.perf_counter() - compute_t0

    PROFILE_LOG["compute_tcav_calls"] += 1
    PROFILE_LOG["compute_tcav_total_sec"] += total_dt

    profile_stats["compute_tcav_total_sec"] = total_dt

    print(f"[TIME][COMPUTE_TCAV_TOTAL] sec={total_dt:.4f}")

    out = {
        "runs": results_all,
        "per_var_runs": results_per_var,
        "variables": VAR_NAMES,
        "pca_by_layer": pca_by_layer,
        "pca_segments": [],
        "timing": profile_stats,
    }

    print("TCAV Done!")
    print("=====================================\n")
    return out

def tcav_worker(job_id, payload):
    try:
        with tcav_lock:   # optional: only one TCAV at a time
            result = compute_tcav(payload)
        tcav_jobs[job_id]["status"] = "done"
        tcav_jobs[job_id]["result"] = result
    except Exception as e:
        tcav_jobs[job_id]["status"] = "error"
        tcav_jobs[job_id]["error"] = str(e)
        print(f"[TCAV] job {job_id} failed:", e)

@app.route("/tcav_start", methods=["POST"])
def tcav_start():
    payload = request.get_json(force=True) or {}
    job_id = uuid.uuid4().hex
    tcav_jobs[job_id] = {"status": "running", "result": None, "error": None}
    t = threading.Thread(target=tcav_worker, args=(job_id, payload), daemon=True)
    t.start()
    print(f"[TCAV] started job {job_id}")
    return jsonify({"job_id": job_id})


@app.get("/tcav_status/<job_id>")
def tcav_status(job_id):
    job = tcav_jobs.get(job_id)
    if job is None:
        return jsonify({"error": "unknown job"}), 404

    # done → include result; running/error → only status/error
    if job["status"] == "done":
        return jsonify({"status": "done", "result": job["result"]})
    elif job["status"] == "error":
        return jsonify({"status": "error", "error": job["error"]})
    else:
        return jsonify({"status": job["status"]})
    
@app.get("/profile_stats")
def profile_stats():
    return jsonify(PROFILE_LOG)


if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=False)
    # app.run(debug=True)