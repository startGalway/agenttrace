PY ?= .venv/bin/python
DB ?= data/agenttrace.db
export PYTHONPATH := src

.PHONY: help install test demo eval eval-budget serve clean docker-build docker-up

help:
	@echo "make install      创建虚拟环境并安装依赖（含 dev）"
	@echo "make test         运行全部测试"
	@echo "make demo         离线跑一遍：埋点 → 录制 → 重放 → 比对"
	@echo "make eval         运行回归评测集并输出报告"
	@echo "make eval-budget  运行预算回归集（预期失败，用于验证拦截能力）"
	@echo "make serve        启动服务与看板 (http://127.0.0.1:8000)"
	@echo "make docker-up    使用 docker compose 启动"

install:
	python3 -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

demo:
	$(PY) -m agenttrace.cli demo --db $(DB)

eval:
	$(PY) -m agenttrace.cli eval run examples/datasets/regression.yaml \
		--db $(DB) --report reports/regression.md --json reports/regression.json

eval-budget:
	$(PY) -m agenttrace.cli eval run examples/datasets/budget_guard.yaml \
		--db $(DB) --report reports/budget_guard.md --no-fail

serve:
	$(PY) -m agenttrace.cli serve --db $(DB) --datasets-dir examples/datasets

clean:
	rm -rf .pytest_cache reports data/*.db data/*.db-wal data/*.db-shm
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

docker-build:
	docker build -t agenttrace:latest .

docker-up:
	docker compose up --build
