import asyncio
import concurrent.futures


def run_async(coro):
    """Запускает async-корутину из синхронного контекста (Streamlit/CLI).

    asyncio.get_event_loop() бросает RuntimeError в uvloop (Streamlit scriptThread)
    когда нет текущего loop — используем get_running_loop() чтобы отличить
    «loop запущен» от «loop отсутствует».
    """
    try:
        loop = asyncio.get_running_loop()
        # Есть работающий loop (например, Jupyter) — запускаем в отдельном потоке
        with concurrent.futures.ThreadPoolExecutor() as pool:
            future = pool.submit(asyncio.run, coro)
            return future.result()
    except RuntimeError:
        # Нет работающего loop — создаём новый через asyncio.run
        return asyncio.run(coro)
