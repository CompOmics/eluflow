import keras 
import keras_hub
import tensorflow as tf
import tensorflow_text as tf_text


SMILES_REGEX_PATTERN = (
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.="
    r"|#|-|\+|\\|\/|:|~|@|\?|>>?|\*|\$|\%[0-9]{2}|[0-9])"
)


@keras.saving.register_keras_serializable(package='eluflow')
class Tokenizer(keras.layers.TextVectorization):
    '''SMILES Tokenizer.
    
    Inherits from `keras.layers.TextVectorization`.
    
    Args:
        split: 
            A callable that splits strings. If not specified,
            tf_text.regex_split will be used.
    '''
    def __init__(
        self,
        split = None,
        vocabulary: list[str] | None = None,
        sequence_length: int | None = None,
        encoding: str = 'utf-8',
        name: str | None = None,
        **kwargs,
    ) -> None:
        sequence_length = kwargs.pop(
            'output_sequence_length', sequence_length
        )
        if split is None:
            split = pretokenize
        super().__init__(
            split=pretokenize,
            vocabulary=vocabulary,
            output_sequence_length=sequence_length,
            encoding=encoding,
            name=name,
            ngrams=None,
            max_tokens=None,
            standardize=None,
            output_mode='int',
            pad_to_max_tokens=False,
            idf_weights=None,
            sparse=False,
            ragged=False,
            **kwargs,
        )


@keras.saving.register_keras_serializable(package='eluflow')
class Attention(keras.layers.MultiHeadAttention):
    '''Rotary Multi-Head Attention.
    
    Inherits from `keras.layers.MultiHeadAttention` and uses 
    `keras_hub.layers.RotaryEmbedding` internally.

    Args:
        num_heads: 
            Number of attention heads.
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
        # Rotary Embedding specific arguments
        max_wavelength: int = 10000,
        scaling_factor: float = 1.0,
        rope_type: str = "linear",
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
        
        self.max_wavelength = max_wavelength
        self.scaling_factor = scaling_factor
        self.rope_type = rope_type

        self.rotary_embedding = keras_hub.layers.RotaryEmbedding(
            max_wavelength=self.max_wavelength,
            scaling_factor=self.scaling_factor,
            rope_type=self.rope_type,
        )
    def _compute_attention(
        self, 
        query: tf.Tensor, 
        key: tf.Tensor, 
        value: tf.Tensor, 
        attention_mask: tf.Tensor | None = None, 
        training: bool | None = None,
    ) -> tuple[tf.Tensor, tf.Tensor]:
        return super()._compute_attention(
            query=self.rotary_embedding(query), 
            key=self.rotary_embedding(key), 
            value=value, 
            attention_mask=attention_mask, 
            training=training
        )
    
    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "max_wavelength": self.max_wavelength,
            "scaling_factor": self.scaling_factor,
            "rope_type": self.rope_type,
        })
        return config
    

@keras.saving.register_keras_serializable(package='eluflow')
def pretokenize(smiles: tf.Tensor) -> tf.RaggedTensor:
    '''SMILES pretokenizer.
    
    Default choice for the SMILES tokenizer. 

    Args:
        smiles:
            A batch of SMILES strings.
    '''
    return tf_text.regex_split(smiles, SMILES_REGEX_PATTERN, SMILES_REGEX_PATTERN)
