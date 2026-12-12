"""EyeMamba model. The BSSM layer (MambaLite) keeps the original variable layout
and layer names, so checkpoints from the original code still load."""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers as L
from tensorflow.keras import regularizers

APPS = tf.keras.applications

# backbone -> (constructor, input normalisation applied inside the model)
# EfficientNet and ConvNeXt contain their own rescaling/normalisation and take [0,255].
# ResNet50 and VGG19 need caffe-style preprocessing (RGB->BGR, ImageNet mean subtraction).
BACKBONES = {f"EfficientNetB{i}": (getattr(APPS, f"EfficientNetB{i}"), None) for i in range(8)}
BACKBONES.update({
    "ResNet50": (APPS.ResNet50, APPS.resnet50.preprocess_input),
    "VGG19": (APPS.VGG19, APPS.vgg19.preprocess_input),
    "ConvNeXtLarge": (APPS.ConvNeXtLarge, None),
})


class MambaLite(L.Layer):
    """Bidirectional gated linear recurrence over the flattened feature map.

    LN -> DWConv3x3 -> flatten (row-major) -> Dense(3C) -> [x, g, delta]
    u = sigmoid(g) * (x + delta)
    h_l = h_{l-1} * a + u_l * b,  a = sigmoid(a_raw), per-channel, NOT input dependent
    y = h_fwd + h_bwd  (direction='bi')  or  y = h_fwd  (direction='fwd')
    y -> Dense(C) -> reshape -> drop path -> + residual
    """

    def __init__(self, drop_path=0.0, l2_reg=1e-5, direction="bi", **kwargs):
        super().__init__(**kwargs)
        assert direction in ("bi", "fwd")
        self.direction = direction
        self.drop_path = drop_path
        self.l2_reg = l2_reg
        self.ln = L.LayerNormalization(epsilon=1e-6)
        self.dw_conv = L.DepthwiseConv2D(kernel_size=3, padding="same",
                                         depthwise_regularizer=regularizers.l2(l2_reg))

    def build(self, input_shape):
        _, self.H, self.W, self.C = input_shape
        self.proj = L.Dense(3 * self.C, use_bias=True,
                            kernel_regularizer=regularizers.l2(self.l2_reg))
        self.a_raw = self.add_weight(name="a_raw", shape=(self.C,), initializer="zeros",
                                     trainable=True)
        self.b = self.add_weight(name="b", shape=(self.C,), initializer="ones", trainable=True)
        self.pw_out = L.Dense(self.C, use_bias=True,
                              kernel_regularizer=regularizers.l2(self.l2_reg))
        super().build(input_shape)

    def call(self, x, training=False):
        residual = x
        x = self.dw_conv(self.ln(x))
        B, H, W, C = tf.unstack(tf.shape(x))
        x_seq = tf.reshape(x, [B, H * W, C])
        x_proj, gate, delta = tf.split(self.proj(x_seq), 3, axis=-1)
        u = tf.sigmoid(gate) * (x_proj + delta)
        a = tf.cast(tf.sigmoid(self.a_raw), u.dtype)
        b = tf.cast(self.b, u.dtype)
        u_T = tf.transpose(u, [1, 0, 2])                      # (L, B, C)
        step = lambda prev, cur: prev * a + cur * b
        init = tf.zeros_like(u_T[0])
        y_T = tf.scan(step, u_T, initializer=init)
        if self.direction == "bi":
            y_bwd = tf.reverse(tf.scan(step, tf.reverse(u_T, axis=[0]), initializer=init), axis=[0])
            y_T = y_T + y_bwd
        y = self.pw_out(tf.transpose(y_T, [1, 0, 2]))
        y = tf.reshape(y, [B, H, W, C])
        if training and self.drop_path > 0.0:
            keep = 1.0 - self.drop_path
            mask = tf.floor(keep + tf.random.uniform((tf.shape(y)[0], 1, 1, 1), dtype=y.dtype))
            y = y * mask / keep
        return residual + y


def _ss2d_recurrence(delta, Bm, Cm, u, A):
    """Selective-scan recurrence of one scan direction. The (B,L,d,N) tensors are recomputed
    in the backward pass (gradient checkpointing) to save GPU memory; results are identical."""
    dA = tf.exp(delta[..., None] * A)                                            # (B,L,d,N)
    dBu = delta[..., None] * Bm[:, :, None, :] * u[..., None]                    # (B,L,d,N)
    dA_T = tf.transpose(dA, [1, 0, 2, 3]); dBu_T = tf.transpose(dBu, [1, 0, 2, 3])
    h0 = tf.zeros_like(dBu_T[0])
    hs = tf.scan(lambda h, e: e[0] * h + e[1], (dA_T, dBu_T), initializer=h0)    # (L,B,d,N)
    return tf.einsum("lbdn,bln->bld", hs, Cm)


_ss2d_recurrence_ckpt = tf.recompute_grad(_ss2d_recurrence)


class SS2D(L.Layer):
    """VMamba-style 2-D selective scan block (re-implemented in TensorFlow, after Liu et al.,
    "VMamba: Visual State Space Model", NeurIPS 2024). Replaces the BSSM for comparison.

    LN -> in_proj (2*d_inner) -> [x, z]; x -> DWConv3x3 -> SiLU
    four scan orders (row-major fwd/bwd, column-major fwd/bwd), each a selective SSM with
    input-dependent delta, B, C (S6):  h_t = exp(delta_t*A) h_{t-1} + delta_t B_t x_t,  y_t = C_t h_t + D x_t
    sum of the four -> LN -> * SiLU(z) -> out_proj (C) -> drop path -> + residual
    """

    def __init__(self, d_inner=512, d_state=16, drop_path=0.0, l2_reg=1e-5, **kwargs):
        super().__init__(**kwargs)
        self.d_inner, self.d_state = d_inner, d_state
        self.drop_path, self.l2_reg = drop_path, l2_reg
        self.dt_rank = max(1, int(np.ceil(d_inner / 16)))
        self.K = 4

    def build(self, input_shape):
        _, H, W, C = input_shape
        d, N, R, K = self.d_inner, self.d_state, self.dt_rank, self.K
        reg = regularizers.l2(self.l2_reg)
        self.ln_in = L.LayerNormalization(epsilon=1e-6)
        self.in_proj = L.Dense(2 * d, use_bias=False, kernel_regularizer=reg)
        self.dw = L.DepthwiseConv2D(3, padding="same")
        self.x_proj = [L.Dense(R + 2 * N, use_bias=False) for _ in range(K)]
        rng = np.random.default_rng(0)
        dt = np.exp(rng.uniform(np.log(1e-3), np.log(1e-1), size=(K, d))).clip(1e-4)
        inv_softplus = dt + np.log(-np.expm1(-dt))
        self.dt_proj = [L.Dense(d, use_bias=True,
                                bias_initializer=tf.keras.initializers.Constant(inv_softplus[k]))
                        for k in range(K)]
        a_init = np.log(np.tile(np.arange(1, N + 1, dtype=np.float32), (K, d, 1)))
        self.A_log = self.add_weight(name="A_log", shape=(K, d, N),
                                     initializer=tf.keras.initializers.Constant(a_init))
        self.D = self.add_weight(name="D", shape=(K, d), initializer="ones")
        self.ln_out = L.LayerNormalization(epsilon=1e-6)
        self.out_proj = L.Dense(C, use_bias=False, kernel_regularizer=reg)
        super().build(input_shape)

    def _scan(self, u, k):
        """u: (B, L, d) float32 -> y: (B, L, d)."""
        N, R = self.d_state, self.dt_rank
        dbc = tf.cast(self.x_proj[k](u), tf.float32)
        dt, Bm, Cm = tf.split(dbc, [R, N, N], axis=-1)
        delta = tf.nn.softplus(tf.cast(self.dt_proj[k](dt), tf.float32))       # (B,L,d)
        A = -tf.exp(tf.cast(self.A_log[k], tf.float32))                          # (d,N)
        y = _ss2d_recurrence_ckpt(delta, Bm, Cm, u, A)
        return y + u * tf.cast(self.D[k], tf.float32)

    def call(self, x, training=False):
        residual = x
        Bsz, H, W = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2]
        xz = self.in_proj(self.ln_in(x))
        xs, z = tf.split(xz, 2, axis=-1)
        xs = tf.nn.silu(self.dw(xs))
        xf = tf.cast(xs, tf.float32)
        d = self.d_inner
        row = tf.reshape(xf, [Bsz, H * W, d])                                    # row-major
        col = tf.reshape(tf.transpose(xf, [0, 2, 1, 3]), [Bsz, H * W, d])        # column-major
        y_row = self._scan(row, 0) + tf.reverse(self._scan(tf.reverse(row, [1]), 1), [1])
        y_col = self._scan(col, 2) + tf.reverse(self._scan(tf.reverse(col, [1]), 3), [1])
        y_col = tf.transpose(tf.reshape(y_col, [Bsz, W, H, d]), [0, 2, 1, 3])
        y = tf.reshape(y_row, [Bsz, H, W, d]) + y_col
        y = tf.cast(self.ln_out(y), xs.dtype) * tf.nn.silu(z)
        y = self.out_proj(y)
        if training and self.drop_path > 0.0:
            keep = 1.0 - self.drop_path
            mask = tf.floor(keep + tf.random.uniform((tf.shape(y)[0], 1, 1, 1), dtype=y.dtype))
            y = y * mask / keep
        return residual + y


def build_model(cfg):
    m, d = cfg["model"], cfg["data"]
    ws, nc, l2 = d["image_size"], d["num_classes"], m["l2_reg"]
    ctor, prep = BACKBONES[m["backbone"]]

    inp = L.Input((ws, ws, 3), name="image")
    x = inp
    if prep is not None:
        x = L.Lambda(prep, name="backbone_preprocess", dtype="float32")(x)
    kwargs = dict(input_tensor=x, weights=m["pretrained"], include_top=False)
    if m["backbone"] == "ConvNeXtLarge":
        kwargs["include_preprocessing"] = True
    base = ctor(**kwargs)

    x = L.SpatialDropout2D(m["spatial_dropout"], name="spatial_drop_backbone")(base.output)
    if m["bssm"] in ("bi", "fwd"):
        x = MambaLite(drop_path=m["drop_path"], l2_reg=l2, direction=m["bssm"],
                      name="mamba_lite_1")(x)
    elif m["bssm"] == "ss2d":
        x = SS2D(d_inner=m.get("ss2d_d_inner", 512), d_state=m.get("ss2d_d_state", 16),
                 drop_path=m["drop_path"], l2_reg=l2, name="ss2d_1")(x)
    elif m["bssm"] != "none":
        raise ValueError(f"model.bssm must be bi | fwd | none | ss2d, got {m['bssm']}")
    x = L.GlobalAveragePooling2D(name="gap")(x)
    x = L.Dropout(m["head_dropout1"], name="head_drop1")(x)
    x = L.Dense(m["head_units"], activation="relu", kernel_regularizer=regularizers.l2(l2),
                name="head_fc")(x)
    x = L.Dropout(m["head_dropout2"], name="head_drop2")(x)
    x = L.Dense(nc, kernel_regularizer=regularizers.l2(l2), name="pred")(x)
    out = L.Activation("softmax", dtype="float32", name="softmax")(x)
    model = tf.keras.Model(inp, out, name=f"{m['backbone']}_BSSM-{m['bssm']}")
    return model, base


def count_params(model, base):
    n = lambda ws: int(sum(tf.keras.backend.count_params(w) for w in ws))
    total = n(model.weights)
    backbone = n(base.weights)
    names = [l.name for l in model.layers]
    bssm = (n(model.get_layer("mamba_lite_1").weights) if "mamba_lite_1" in names else
            n(model.get_layer("ss2d_1").weights) if "ss2d_1" in names else 0)
    return {"total": total, "backbone": backbone, "bssm": bssm,
            "head": total - backbone - bssm,
            "trainable": n(model.trainable_weights)}
