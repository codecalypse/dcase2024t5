import numpy as np
import torch
from transformer_model import EncoderDecoderTransformer


def main():
    n = 20
    m = 128
    p = 12
    k = 3

    context = torch.randn(1, n, m)
    query = torch.randn(k, n, m)

    model = EncoderDecoderTransformer(
        d_model=m,
        n_heads=8,
        ffn_dim=256,
        num_encoder_layers=1,
        num_decoder_layers=1,
        num_classes=p,
        dropout=0.1,
        use_positional_encoding=True,
    )

    with torch.no_grad():
        out = model(context, query)  # (k, n, p)

    out_np = out.permute(0, 2, 1).numpy()
    print('output shape (k, p, n):', out_np.shape)


if __name__ == '__main__':
    main()
