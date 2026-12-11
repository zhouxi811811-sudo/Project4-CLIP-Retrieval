"""Student implementation of the final project's image encoder.

Complete TODO-01 through TODO-06 using NumPy. Model parameters are supplied.
The public classes retain the final project's interface. helpers.py is provided.
"""
import numpy as np
from helpers import LayerNorm, GELU, attention_weights, causal_mask, unit_vector


class MultiHeadAttention:
    def __init__(self, weights, prefix, heads):
        self.qkv_weight = weights[prefix + '.in_proj_weight']  # [3D,D]
        self.qkv_bias = weights[prefix + '.in_proj_bias']      # [3D]
        self.out_weight = weights[prefix + '.out_proj.weight']  # [D,D]
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads
        self.width = self.out_bias.shape[0]
        self.head_dim = self.width // heads

    def split_heads(self, x):
        """TODO-02. Input [B,N,D], return [B,H,N,D/H].

        In this image model D=768, H=12 and D/H=64. Use reshape/transpose.
        Research the head organization independently. Preserve token order.
        """
        # TODO-02 contract: [B,N,D] to [B,H,N,D/H].
        # Image model: D=768, H=12, D/H=64.
        batch_size, token_count, _ = x.shape #[B,N,D]
        # 先在每个token内部拆分特征，再移动head轴
        grouped = x.reshape(batch_size, token_count, self.heads, self.head_dim)#D:一个token的维度 head_dim:每个头的维度
        return grouped.transpose(0, 2, 1, 3)#后面要对每个注意力头独立计算注意力，把Head放Token前面，矩阵乘法就能直接对每个头进行批量运算

    def __call__(self, x, causal=False):
        # Given: stored linear weights use [out,in]. Parameters stay fixed.
        qkv = x @ self.qkv_weight.T + self.qkv_bias
        q = self.split_heads(qkv[:, :, :self.width])
        k = self.split_heads(qkv[:, :, self.width:2*self.width])
        v = self.split_heads(qkv[:, :, 2*self.width:])

        # TODO-03a: query/key comparisons, 由sqrt(head_dim)缩放.
        # q,k,v: [B,H,N,64]. scores must have [B,H,N,N].
        # Preserve batch/head groups and exchange only key token/feature axes.交换k最后两维（矩阵转置）
        scale = np.sqrt(np.float32(self.head_dim))
        scores = (q @ k.swapaxes(-2, -1)) / scale # @只对最后两个维度做矩阵乘法，则前面的B和H被保留

        # Given for later text-encoder compatibility. Images use causal=False.
        if causal:
            scores = causal_mask(scores)
        coefficients = attention_weights(scores)  # supplied numerical helper

        # TODO-03b: mix value rows using coefficients; then join head outputs.
        # context: [B,H,N,64], merged: [B,N,D].
        context = coefficients @ v  #用注意力权重混合value 得到[B,H,N,64]
        batch_size, _, token_count, _ = context.shape  #获取batch和token的数量
        # 先恢复token为主的顺序，再拼接头特征
        merged = context.transpose(0, 2, 1, 3).reshape(
            batch_size, token_count, self.width
        )

        # TODO-03c: output projection, using out_weight and out_bias.输出投影
        # Return [B,N,D]. 把不同注意力头的信息进行线性组合，形成新的特征表示
        return merged @ self.out_weight.T + self.out_bias


class TransformerBlock:
    def __init__(self, weights, prefix, heads):
        self.norm1 = LayerNorm(weights[prefix+'.ln_1.weight'], weights[prefix+'.ln_1.bias'])
        self.norm2 = LayerNorm(weights[prefix+'.ln_2.weight'], weights[prefix+'.ln_2.bias'])
        self.attention = MultiHeadAttention(weights, prefix+'.attn', heads)
        self.fc1_weight = weights[prefix+'.mlp.c_fc.weight']  # [4D,D]
        self.fc1_bias = weights[prefix+'.mlp.c_fc.bias']
        self.fc2_weight = weights[prefix+'.mlp.c_proj.weight']  # [D,4D]
        self.fc2_bias = weights[prefix+'.mlp.c_proj.bias']
        self.gelu = GELU()

    def __call__(self, x, causal=False):
        # 对每个token进行归一化，并计算其注意力更新
        update = self.attention(self.norm1(x), causal=causal)

        # TODO-04a: 第一次残差连接：Attention+残差，将其命名为reesidual(残差)
        residual = x + update

        # Given: the second Norm and the exact checkpoint activation helper.
        u = self.norm2(residual)

        # TODO-04b: MLP = GELU(u @ W1.T + b1) @ W2.T + b2. 第二次残差连接：MLP+残差
        # hidden: [B,N,3072], mlp_update: [B,N,768] for the image tower.
        # Return residual + mlp_update. Both residual paths retain [B,N,D].
        hidden = self.gelu(u @ self.fc1_weight.T + self.fc1_bias) #调用helpers.py提供的GELU
        mlp_update = hidden @ self.fc2_weight.T + self.fc2_bias
        # The residual path retains the input to Norm 2.
        return residual + mlp_update


class ImageEncoder:
    def __init__(self, weights):
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072)
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        self.position = weights['visual.positional_embedding']  # [50,768]
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])
        self.blocks = [TransformerBlock(weights, 'visual.transformer.resblocks.' + str(i), 12)
                       for i in range(12)]
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']  # [768,512], already [in,out]

    def patchify(self, images):
        """TODO-01. [B,3,224,224] -> [B,49,3072].

        Visit patches left to right, then top to bottom. Within a patch, flatten
        C,H,W in that order. Each 32x32 RGB patch contributes 3*32*32 values.
        Use reshape/transpose. Do not resize the already-prepared input.
        """
        # TODO-01: 先拆网格，再交换维度，最后展平
        # Input [B,3,224,224], return [B,49,3072].切块大小：32*32，49个patch
        batch_size = images.shape[0]#获取图片数量
        # Axes: 图片数量, RGB通道（channel）, patch 行数, patch内部行数, patch 列数, patch内部列数.
        grid = images.reshape(batch_size, 3, 7, 32, 7, 32)#224/32=7
        # 调整维度：从左到右，从上到下取patch，每个patch内部按C，H，W的顺序存储数字
        ordered = grid.transpose(0, 2, 4, 1, 3, 5)
        return ordered.reshape(batch_size, 49, 3072)

    def embed(self, images):
        patches = self.patchify(images)  # [B,49,3072]

        # TODO-05a: 将 patches 映射到 [B,49,768]. 无 patch bias.
        embedded = patches @ self.patch_weight.T

        # Given: one supplied CLS row per image.
        cls = np.tile(self.cls, (images.shape[0], 1, 1)) #cls.shape=(B,1,768)

        # TODO-05b: 在token 轴的最前面拼接CLS, 然后加上可学习的self.position.
        # 返回 [B,50,768]. 添加 self.position.
        tokens = np.concatenate((cls, embedded), axis=1) #[B,50,768]
        return tokens + self.position

    def encode_tokens(self, images):
        """Provided assembly of token input and the 12 blocks; [B,50,768]."""
        x = self.pre_norm(self.embed(images))
        for block in self.blocks:
            x = block(x)
        return x

    def __call__(self, images):
        """TODO-06. 为每张照片返回一个归一化后的输出 token形状为[B,512]."""
        tokens = self.encode_tokens(images)

        # 选择 CLS, 运用 post_norm（后置归一化）, 并用 self.projection（投影矩阵）进行投影.
        # [B,50,768] -> [B,768] -> [B,512]. 代码里的self.projection已经是 [in,out].
        # 将投影后的数组命名为output. The final unit-vector helper is given.
        cls_tokens = tokens[:, 0, :] #提取cls token
        normalized = self.post_norm(cls_tokens)
        # visual.proj 的输入特征已经存在他的第一个轴上了.
        output = normalized @ self.projection

        return unit_vector(output)
