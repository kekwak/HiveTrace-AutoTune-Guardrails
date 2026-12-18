# HTTP-сервинг HiveTrace на CPU

Образ исполняет одну конфигурацию из плана. Для CPU подходят планы Transformers
v1 и экспортированные классификаторы v2 с CPU-рантаймом. Чекпойнт и правила
остаются в плане. Нативные Linux/CUDA-адаптеры требуют отдельно подготовленного
образа и проверки на GPU.

## Локально через Docker Compose

Команды выполняются из корня репозитория.

```bash
export HIVETRACE_PLAN_DIR="$(mktemp -d)"
chmod 755 "$HIVETRACE_PLAN_DIR"
uv run --locked --extra hub guardrail-tuner plan KoalaAI/Text-Moderation \
  --revision 838ade0edb66dcffc5532d08ff6ed5c899abfb5c --device cpu \
  > "$HIVETRACE_PLAN_DIR/plan.json"
docker compose up --build --wait --wait-timeout 300
curl -fsS http://127.0.0.1:8000/readyz
curl -fsS http://127.0.0.1:8000/infer \
  -H 'Content-Type: application/json' \
  -d '{"inputs":["The meeting starts at noon."]}'
```

Первый запуск загружает веса в отдельный Docker-том. Если веса уже есть в
локальном кэше, перед запуском можно задать
`HIVETRACE_HUB_CACHE="$HOME/.cache/huggingface/hub"` и `HF_HUB_OFFLINE=1`.
Монтируется только подкаталог `hub`. Контейнер запускается от UID 10001,
поэтому монтируемые планы и веса должны быть доступны ему на чтение. Для закрытых весов подготовьте отдельный
кэш или пакет модели в своей инфраструктуре. По умолчанию порт доступен только
на localhost. `docker compose down` останавливает сервис и сохраняет модельный кэш.

## Kubernetes через Helm

Соберите образ для архитектуры узлов и поместите его в доступный кластеру
registry. Зафиксируйте digest образа и используйте новое имя ConfigMap для каждой
версии плана. Для экспортированных весов используйте существующий PVC
через `plan.existingClaim`. План и его артефакты должны находиться вместе.
Относительные пути в плане разрешаются от каталога плана.

```bash
kubectl create configmap hivetrace-plan-v1 --from-file=plan.json="$HIVETRACE_PLAN_DIR/plan.json"
helm upgrade --install hivetrace deploy/helm/hivetrace \
  --set image.repository=registry.example/hivetrace-serve \
  --set image.digest=sha256:REPLACE_WITH_IMAGE_DIGEST \
  --set plan.configMap=hivetrace-plan-v1 \
  --wait --timeout 7m
kubectl port-forward svc/hivetrace 8000:8000
```

Прогрев завершает startup probe. Readiness снимает реплику с обслуживания,
а liveness перезапускает её при сбое воркера. Сервис использует ClusterIP.
Для внешнего доступа подключите шлюз с TLS и аутентификацией.

Перед выкладкой прогоните `/readyz`, `/infer` и `/metrics` на том же плане.
Сверьте прикладные выходы с `run` и сохраните digest образа вместе с версией
плана. Для отката используйте `helm rollback hivetrace REVISION --wait`.
Сохраняйте ConfigMap или PVC предыдущего релиза, пока нужен откат.
