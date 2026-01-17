import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTMModel(nn.Module):
    """
    LSTM модель для задачи предсказания следующего токена.
    """

    def __init__(self, vocab_size: int, embedding_dim: int = 128,
                 hidden_dim: int = 128,
                 num_layers: int = 2, dropout: float = 0.1):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        x = self.embedding(x)
        # output: [batch, seq, hidden_dim]
        output, hidden = self.lstm(x, hidden)
        output = self.dropout(output)
        logits = self.fc(output)
        return logits, hidden

    @torch.no_grad()
    def generate(self, prompt, max_len=1, temperature=1.0):
        self.eval()
        if prompt.dim() == 1:
            prompt = prompt.unsqueeze(0)  # [1, seq_len]

        generated = prompt

        # 1. Прогоняем весь промпт один раз, чтобы получить начальное скрытое состояние
        logits, hidden = self.forward(prompt)

        # Берем только последний токен для начала цикла генерации
        last_token = prompt[:, -1:]

        for _ in range(max_len):
            # 2. Подаем ТУЛЬКО последний токен и накопленный hidden
            logits, hidden = self.forward(last_token, hidden)

            # Применяем температуру
            next_token_logits = logits[:, -1, :] / max(temperature, 1e-6)
            probs = F.softmax(next_token_logits, dim=-1)

            # Сэмплируем следующий токен
            next_token = torch.multinomial(probs, num_samples=1)

            # Добавляем в общую последовательность и обновляем текущий токен
            generated = torch.cat([generated, next_token], dim=1)
            last_token = next_token

        return generated