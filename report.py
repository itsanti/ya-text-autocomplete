import matplotlib.pyplot as plt

# Данные из вашего лога
epochs = list(range(1, 11))
train_loss = [6.7687, 6.1153, 5.8971, 5.9173, 5.8738, 5.9419, 6.0276, 6.0794, 6.1279, 6.1321]
val_loss = [6.1436, 5.9157, 5.8838, 5.8846, 5.9486, 5.9664, 6.0336, 6.1433, 6.1808, 6.2502]
rouge_scores = [0.1149, 0.1280, 0.1377, 0.1435, 0.1441, 0.1513, 0.1526, 0.1476, 0.1517, 0.1547]

fig, ax1 = plt.subplots(figsize=(10, 6))

# График Loss
ax1.set_xlabel('Эпохи')
ax1.set_ylabel('Loss', color='tab:red')
ax1.plot(epochs, train_loss, label='Train Loss', color='tab:orange', linestyle='--', marker='o')
ax1.plot(epochs, val_loss, label='Val Loss', color='tab:red', linewidth=3, marker='s')
ax1.tick_params(axis='y', labelcolor='tab:red')
ax1.grid(True, alpha=0.3)

# Добавляем вторую ось для ROUGE
ax2 = ax1.twinx()
ax2.set_ylabel('ROUGE-1', color='tab:blue')
ax2.plot(epochs, rouge_scores, label='ROUGE-1', color='tab:blue', marker='x')
ax2.tick_params(axis='y', labelcolor='tab:blue')

# Отметка точки переобучения
plt.axvline(x=4, color='green', linestyle=':', label='Optimal Stop (Epoch 4)')

plt.title('Динамика обучения LSTM: Loss vs ROUGE-1')
fig.tight_layout()
ax1.legend(loc='upper left')
ax2.legend(loc='upper right')

plt.show()