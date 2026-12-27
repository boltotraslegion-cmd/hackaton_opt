# Харнесс хакатона «Агент-оптимизатор»

## Для команд

Ваш агент — файл `teams/<имя>.py`. Контракт и лимиты — в `РЕГЛАМЕНТ.md`.
Три мок-команды (`mock_random`, `mock_scipy`, `mock_smart`) — примеры
возрастающей сложности; `mock_broken` — демонстрация того, как харнесс
обрабатывает ошибки.

Тренировочный прогон (со случайными тренировочными инстансами):

```bash
pip install numpy scipy
python3 run_acceptance.py <имя_вашей_команды>
```

## Для организаторов

```bash
python3 test_harness.py                          # 46 юнит-тестов ядра
python3 run_acceptance.py team_a team_b team_c   # приёмка
```

- Скрытые сиды: поменяйте `seed` в `acceptance()` в день приёмки.
- Отчёт: `acceptance_report.json` (таблица рангов + метрики по инстансам:
  скор, зазор, число вызовов, время, статус).

## Состав

- `harness/blackbox.py` — непрерывные функции, сдвиг/поворот/шум, счётчик бюджета
- `harness/combinatorial.py` — генераторы и валидаторы TSP (в т.ч. асимметричного), эталоны
- `harness/scoring.py` — лог-шкала, anytime-AUC, ранговая агрегация
- `run_acceptance.py` — раннер с таймаутами и отчётом
- `teams/` — мок-команды (примеры для участников)
- `teams/react_agent.py` — тестовый участник: ReAct-агент (langchain `create_agent`,
  LLM через Ollama управляет стратегией через инструменты)
- `teams/deep_agent.py` — тестовый участник: deep agent (`deepagents`
  поверх LangGraph, с планированием)
- `teams/agent_common.py` — общее ядро LLM-команд: примитивы оптимизации,
  langchain-инструменты, детерминированный fallback без LLM
  (`HACKATHON_LLM=off` — прогон без LLM, `HACKATHON_MODEL` — имя модели)
- `test_harness.py` — тесты
