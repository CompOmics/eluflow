import keras 
import typing
import keras_hub
import tensorflow as tf
import tensorflow_text as tf_text


@keras.saving.register_keras_serializable(package='eluflow')
class StringVectorizer(keras.layers.TextVectorization):
    '''String vectorizer.
    
    Inherits from `keras.layers.TextVectorization`.

    By default, the `StringVectorizer` tokenizes (batch of) SMILES strings.

    Args:
        vocabulary:
            The vocabulary. If `None`, the layer needs to be adapted via `layer.adapt(data)`.
        output_sequence_length:
            The sequence length of the output. If `None`, the output sequence length will be variable.
        split: 
            A split function. If `None`, a SMILES splitter will be used.
        standardize:
            A standardize function. If `None`, a SMILES standardizer will be used.
        name:
            The name of the layer.
    '''
    def __init__(
        self,
        vocabulary: list[str] | None = None,
        output_sequence_length: int | None = None,
        split: typing.Callable | None = None,
        standardize: typing.Callable | None = None,
        name: str | None = None,
        **kwargs,
    ) -> None:
        
        if split is None:
            split = _default_split_smiles
        
        if standardize is None:
            standardize = _default_standardize_smiles

        super().__init__(
            vocabulary=vocabulary,
            output_sequence_length=output_sequence_length,
            split=split,
            standardize=standardize,
            name=name,
            encoding='utf-8',
            ngrams=None,
            max_tokens=None,
            output_mode='int',
            pad_to_max_tokens=False,
            idf_weights=None,
            sparse=False,
            ragged=False,
            **kwargs,
        )


@keras.saving.register_keras_serializable(package='eluflow')
class Transformer(keras.layers.Layer):
    '''Transformer decoder.
    
    Args:
        embedding_dim:
            The embedding dim.
        num_heads:
            Number of attention heads.
    '''
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        dropout_rate: float = 0.0, 
        kernel_initializer: str | keras.initializers.Initializer = 'glorot_uniform',
        bias_initializer: str | keras.initializers.Initializer = 'zeros',
        normalize_first: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.dropout_rate = dropout_rate
        self.kernel_initializer = keras.initializers.get(kernel_initializer)
        self.bias_initializer = keras.initializers.get(bias_initializer)
        self.normalize_first = normalize_first
        self.supports_masking = True

        self.self_attention = RotaryMultiHeadAttention(
            num_heads=self.num_heads, 
            key_dim=self.embedding_dim // self.num_heads, 
            dropout=self.dropout_rate,
            kernel_initializer=self.kernel_initializer,
            bias_initializer=self.bias_initializer,
        )
        self.feedforward = SwishGatedFeedFowardNetwork(
            embedding_dim=self.embedding_dim, 
            intermediate_dim=(self.embedding_dim * 4),
        )

        self.layernorm_1 = keras.layers.LayerNormalization()
        self.layernorm_2 = keras.layers.LayerNormalization()

        self.dropout_1 = keras.layers.Dropout(self.dropout_rate)
        self.dropout_2 = keras.layers.Dropout(self.dropout_rate)

    def call(self, inputs: tf.Tensor, use_causal_mask: bool = False) -> tf.Tensor:
        if self.normalize_first:
            x = self.layernorm_1(inputs)
            attention = self.self_attention(x, x, use_causal_mask=use_causal_mask)
            intermediate = inputs + self.dropout_1(attention)
            x = self.layernorm_2(intermediate)
            out = self.feedforward(x)
            return intermediate + self.dropout_2(out)
        else:
            attention = self.self_attention(inputs, inputs, use_causal_mask=use_causal_mask)
            intermediate = self.layernorm_1(inputs + self.dropout_1(attention))
            out = self.feedforward(intermediate)
            return self.layernorm_2(intermediate + self.dropout_2(out))

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "embedding_dim": self.embedding_dim,
            "num_heads": self.num_heads,
            "dropout_rate": self.dropout_rate,
            "kernel_initializer": keras.initializers.serialize(self.kernel_initializer),
            "bias_initializer": keras.initializers.serialize(self.bias_initializer),
            "normalize_first": self.normalize_first,
        })
        return config
    

@keras.saving.register_keras_serializable(package='eluflow')
class RotaryMultiHeadAttention(keras.layers.MultiHeadAttention):
    '''Multi-head self attention with a rotary postional embedding.
    
    Inherits from `keras.layers.MultiHeadAttention`.
    
    Applies `keras_hub.layers.RotaryEmbedding` internally.

    Args:
        num_heads:
            Number of attention heads.
        key_dim:
            The key dimension.
        value_dim:
            The value dimension.
    '''
    def __init__(
        self,
        num_heads: int,
        key_dim: int,
        value_dim: int | None = None,
        dropout: float = 0.0,
        use_bias: bool = True,
        output_shape: tuple[int, ...] | list[int] | None = None,
        kernel_initializer: str | keras.initializers.Initializer = "glorot_uniform",
        bias_initializer: str | keras.initializers.Initializer = "zeros",
        kernel_regularizer: keras.regularizers.Regularizer | None = None,
        bias_regularizer: keras.regularizers.Regularizer | None = None,
        activity_regularizer: keras.regularizers.Regularizer | None = None,
        kernel_constraint: keras.constraints.Constraint | None = None,
        bias_constraint: keras.constraints.Constraint | None = None,
        rotary_embedding_param: dict | None = None,
        **kwargs
    ) -> None:
        super().__init__(
            num_heads=num_heads,
            key_dim=key_dim,
            value_dim=value_dim,
            dropout=dropout,
            use_bias=use_bias,
            output_shape=output_shape,
            kernel_initializer=kernel_initializer,
            bias_initializer=bias_initializer,
            kernel_regularizer=kernel_regularizer,
            bias_regularizer=bias_regularizer,
            activity_regularizer=activity_regularizer,
            kernel_constraint=kernel_constraint,
            bias_constraint=bias_constraint,
            **kwargs
        )
        self.rotary_embedding_param = rotary_embedding_param or {}
        self.rotary_embedding = keras_hub.layers.RotaryEmbedding(
            **self.rotary_embedding_param
        )

    def _compute_attention(
        self, 
        query: tf.Tensor, 
        key: tf.Tensor, 
        value: tf.Tensor, 
        attention_mask: tf.Tensor | None = None, 
        training: bool | None = None,
        return_attention_scores: bool = False,
        use_causal_mask: bool = False,
    ) -> tuple[tf.Tensor, tf.Tensor]:
        if self.use_rotary_embedding:
            query = self.rotary_embedding(query)
            key = self.rotary_embedding(key)
        return super()._compute_attention(
            query=query, 
            key=key, 
            value=value, 
            attention_mask=attention_mask, 
            training=training,
            use_causal_mask=use_causal_mask,
            return_attention_scores=return_attention_scores,
        )
    
    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "rotary_embedding_param": self.rotary_embedding_param,
        })
        return config


@keras.saving.register_keras_serializable(package='eluflow')
class SwishGatedFeedFowardNetwork(keras.layers.Layer):
    '''Feed-forward network with a swish-gated linear unit activation.
    
    Args:
        embedding_dim:
            The embedding dim.
        intermediate_dim:
            The intermediate dim.
    '''
    def __init__(
        self, 
        embedding_dim: int, 
        intermediate_dim: int | None = None, 
        **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self.embedding_dim = embedding_dim
        if intermediate_dim is None:
            intermediate_dim = embedding_dim * 2
        self.intermediate_dim = intermediate_dim

        self.dense_gate_and_up = keras.layers.Dense(
            units=(self.intermediate_dim * 2), use_bias=False
        )
        self.dense_down = keras.layers.Dense(
            units=self.embedding_dim, use_bias=False
        )

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        projected = self.dense_gate_and_up(inputs)
        gate, value = keras.ops.split(projected, 2, axis=-1)
        gated_value = keras.ops.silu(gate) * value 
        return self.dense_down(gated_value)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "embedding_dim": self.embedding_dim,
            "intermediate_dim": self.intermediate_dim,
        })
        return config


_default_smiles_regex_pattern = (
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.="
    r"|#|-|\+|\\|\/|:|~|@|\?|>>?|\*|\$|\%[0-9]{2}|[0-9])"
)

@keras.saving.register_keras_serializable(package='eluflow')
def _default_split_smiles(smiles: tf.Tensor) -> tf.RaggedTensor:
    '''Default SMILES splitter.

    Specifically, splits each SMILES in the batch into "atomic" tokens.

    Args:
        smiles:
            A batch of SMILES strings.
    '''
    return tf_text.regex_split(
        smiles, _default_smiles_regex_pattern, _default_smiles_regex_pattern
    )

@keras.saving.register_keras_serializable(package='eluflow')
def _default_standardize_smiles(smiles: tf.Tensor) -> tf.Tensor:
    '''Default SMILES standarizer.
    
    Specifically, adds a `[BOS]` and `[EOS]` token at the beginning
    and at the end of each SMILES in the batch, respectively.

    Args:
        smiles:
            A batch of SMILES strings.
    '''
    return tf.strings.join(['[BOS]', smiles, '[EOS]'])
