def test_rope():
    dim_model = 128
    n_heads = 8
    seq_len = 100
    layer = RoPELayer(dim_model, n_heads, max_pos_enc_len=100)
    
    x = torch.randn(2, seq_len, dim_model)
    q_rope, k_rope, v = layer(x)

    # Тест 1: Проверка размерностей
    # Ожидаем [Batch, Heads, Seq_len, d_head] -> [2, 8, 10, 16]
    assert q_rope.shape == (2, 8, seq_len, 16), f"Wrong shape: {q_rope.shape}"
    print("✅ Тест размерностей пройден")

    # Тест 2: Сохранение нормы векторов
    # Вращение не должно менять длину вектора (только его направление)
    q_orig = layer.multi_head_in_projection(x).chunk(3, dim=-1)[0]
    q_orig = q_orig.view(2, seq_len, 8, 16).transpose(1, 2)
    
    norm_before = torch.norm(q_orig, dim=-1)
    norm_after = torch.norm(q_rope, dim=-1)
    
    assert torch.allclose(norm_before, norm_after, atol=1e-5), "Norm changed!"
    print("✅ Тест сохранения нормы пройден (L2 norm preserved)")

    # Тест 3: Свойство относительности (самый важный)
    # Скалярное произведение q_m * k_n должно зависеть только от (m - n)
    # Возьмем два разных индекса
    m, n = 2, 5
    dist = n - m # 3
    
    # Считаем dot-product для позиций 2 и 5
    dot1 = (q_rope[:, :, m] * k_rope[:, :, n]).sum(dim=-1)
    
    # Теперь сдвинем обе позиции на +1 (станут 3 и 6)
    dot2 = (q_rope[:, :, m+1] * k_rope[:, :, n+1]).sum(dim=-1)
    
    assert torch.allclose(dot1, dot2, atol=1e-5), "Relative property failed!"
    print("✅ Тест относительного позиционирования пройден")

test_rope()