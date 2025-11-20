import tensorflow as tf
from tensorflow.keras import layers, Model

class PositionalEncoding(layers.Layer):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model

    def call(self, x):
        seq_len = tf.shape(x)[1]
        i = tf.range(self.d_model)[tf.newaxis, :]
        pos = tf.range(seq_len)[:, tf.newaxis]
        angles = pos / tf.pow(10000.0, (2*(i//2))/tf.cast(self.d_model, tf.float32))
        angles = tf.cast(angles, tf.float32)
        pe = tf.where(tf.cast(i%2, tf.bool), tf.sin(angles), tf.cos(angles))
        pe = tf.expand_dims(pe, 0)
        return x + pe

def build_model(input_shape, d_model=64, num_heads=4, ff_dim=128, num_layers=2, lstm_units=64, dropout=0.1):
    inp = layers.Input(shape=input_shape)
    x = layers.Dense(d_model)(inp)
    x = PositionalEncoding(d_model)(x)
    for _ in range(num_layers):
        attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model)(x, x)
        x = layers.LayerNormalization()(x + attn)
        f = layers.Dense(ff_dim, activation='relu')(x)
        f = layers.Dense(d_model)(f)
        x = layers.LayerNormalization()(x + f)
    x = layers.Bidirectional(layers.LSTM(lstm_units))(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(1)(x)
    model = Model(inp, out)
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model
