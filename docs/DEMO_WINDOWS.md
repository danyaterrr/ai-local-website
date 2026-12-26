# Демонстрация на Windows

Нужны PowerShell, Python 3.12 и подготовленный `models/local/joint.joblib`. Модель и корпуса не входят в Git; при отсутствии файла [соберите его по протоколу](JOINT_CEFR.md#воспроизведение). Для первой загрузки MiniLM нужна сеть.

Из корня проекта в PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\go.cmd
```

При готовом окружении достаточно `.\go.cmd`. Откройте [http://127.0.0.1:8501](http://127.0.0.1:8501); для остановки нажмите Ctrl+C.

1. В режиме «Предложение» введите `I left my notebook on the bus yesterday.` и покажите подсказку уровня.
2. В режиме «Текст» введите `Yes! I waited. Yes! I waited.` и покажите четыре строки и распределение. Сводка не проверена как CEFR всего текста.

**Статус проверки:** команды сверены с `go.cmd`; реальный запуск и тесты на Windows пока не выполнялись. [Качество и ограничения модели](ML_EVALUATION.md).
