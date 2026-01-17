# Проект автодополнения текста

В этом проекте реализована система автодополнения текста с использованием:

1. **Собственная LSTM-модель**, обученная на датасете коротких текстов (твитов).
2. **Предобученная трансформер-модель** (DistilGPT-2) для сравнения.

## Структура проекта

```
data/                # train.txt, val.txt, test.txt, raw_dataset.txt
models/              # Сохраненные веса LSTM
src/                 # Скрипты
solution.ipynb       # notebook с обучением и оценкой
```

## Результаты

### Сравнение LSTM и предобученного трансформера (DistilGPT2)

#### 1. LSTM: метрики по эпохам

на базе данных из [train_model_log.txt](train_model_log.txt)

| Эпоха | Train Loss | Val Loss | ROUGE-1 |
|-------|------------|----------|---------|
| 1/10  | 6.7687     | 6.1436   | 0.1149  |
| 2/10  | 6.1153     | 5.9157   | 0.1280  |
| 3/10  | 5.8971     | 5.8838   | 0.1377  |
| 4/10  | 5.9173     | 5.8846   | 0.1435  |
| 5/10  | 5.8738     | 5.9486   | 0.1441  |
| 6/10  | 5.9419     | 5.9664   | 0.1513  |
| 7/10  | 6.0276     | 6.0336   | 0.1526  |
| 8/10  | 6.0794     | 6.1433   | 0.1476  |
| 9/10  | 6.1279     | 6.1808   | 0.1517  |
| 10/10 | 6.1321     | 6.2502   | 0.1547  |

![train](data/train.png)

Модель перестала учить общие правила языка и начала «зубрить» конкретные сочетания слов из тренировочного набора. Оптимальная точка для остановки обучения — 3-я или 4-я эпоха.

**Примеры генерации LSTM после 10-й эпохи:**

- Prompt: *Sometimes I feel like I need a break from*  
  Generated: *sometimes i feel like i need a break from . to hear some home from me . to sleep*

- Prompt: *The new technology will change the way we*  
  Generated: *the new technology will change the way we did it will get up much : , today is*

- Prompt: *One of the best ways to start your morning is*  
  Generated: *one of the best ways to start your morning is this th worked at hasn saw when you mean pic*

---

#### 2. Предобученный трансформер DistilGPT2

**Примеры генерации на тех же промптах:**

- Prompt: *Sometimes I feel like I need a break from*  
  Generated: *Sometimes I feel like I need a break from the normal life that I’ve been through*

- Prompt: *The new technology will change the way we*  
  Generated: *The new technology will change the way we look at the world, and change how our people*

- Prompt: *One of the best ways to start your morning is*  
  Generated: *One of the best ways to start your morning is to stay at the bathroom, not outside the bathroom*

**Примеры генерации на raw датасете твитов:**

- Prefix: *is upset that he can’t update his Facebook by texting it… and might cry as a resu*  
  Target: *lt  School today also. Blah!*  
  Generated: *ent of the incident.*  

- Prefix: *@Kenichan I dived many times for the ball. Managed to save 50%  Th*  
  Target: *e rest go out of bounds*  
  Generated: *a the ball was the last time he had seen a pass for 1st down in the league.*  

**Среднее значение ROUGE-1 на валидационном датасете:** `0.0373`

---

#### 3. Вывод

Метрики: LSTM формально эффективнее в задаче предсказания конкретных токенов из датасета (превосходство по ROUGE-1 почти в 3 раза).

Связность: Предобученный трансформер на голову выше по качеству генерации — его ответы выглядят как осмысленные фразы, в то время как LSTM выдает «словесный салат».

Контекст: Разница в результатах обучена тем, что LSTM проходила обучение непосредственно на целевых данных, а DistilGPT2 использовалась «как есть» (zero-shot), без подстройки под специфику твитов.

Итоговое резюме

Хотя LSTM формально лучше справляется с подражанием конкретному набору данных, её генерации лишены семантической целостности. DistilGPT2 демонстрирует потенциал глубокого понимания языка, однако для достижения высоких метрик на этом датасете ей требуется этап дообучения (Fine-tuning), чтобы «настроиться» на специфичный стиль коротких сообщений.

---

