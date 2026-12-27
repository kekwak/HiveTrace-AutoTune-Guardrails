# Guardrail Tuner в Docker и на Runpod

**Статус:** PR и ручной запуск только собирают и проверяют образ.
Публикация в GHCR возможна только при выпуске GitHub Release с согласованием
конкретной версии. Адреса ниже являются примерами, не заявлением о доступности
образа. Запуск GPU, аренда диска или Pod и изменение видимости требуют
отдельного согласования.

## Запуск по версии

После выпуска подставьте имя пакета и версию из релиза. Для повторяемого
запуска сравните digest с записью выпуска и используйте его вместо тега.

```bash
IMAGE=ghcr.io/owner/package
docker pull "$IMAGE:vX.Y.Z"
GT="$IMAGE@sha256:RELEASE_DIGEST"
docker volume create gt-work
docker run --rm --network none -v gt-work:/workspace "$GT" --help
docker run --rm --network none -v gt-work:/workspace "$GT" gt plan --help
docker run --rm --network none -v gt-work:/workspace "$GT" guardrail-tuner report /workspace/runs/example
```

Для последней команды нужен готовый каталог результата или ZIP на томе.
Для локальной сборки вместо адреса реестра используйте `GT=guardrail-tuner:checked`.
Ни SSH, ни API при обычном запуске не стартуют. Для исполнения модели
нужны совместимые Linux/amd64, драйвер NVIDIA, контейнерный runtime с GPU
и разрешённая проектом видеокарта. Только после согласования добавьте
`--gpus all` перед именем образа. Для сборки GPU не нужен.

| Что | Где |
| --- | --- |
| CLI с serve, quality, onnx | `/opt/guardrail-tuner/cli`; команды в `/usr/local/bin` |
| Основной профиль | `GT_BUILTIN_ENV=/opt/guardrail-tuner/team-rtx`, не каталог `venv` |
| Дополнительные среды и кеш CLI | `XDG_CACHE_HOME=/workspace/.cache` |
| Кеш Hugging Face | `HF_HOME=/workspace/huggingface` |
| Планы, данные, результаты | например, `/workspace/plans`, `/workspace/data`, `/workspace/runs` |

Не монтируйте том поверх `/opt`. Используйте доверенный диск: он содержит
исполняемые среды и может содержать закрытые данные. Не сохраняйте там токены.
В новом конфиге без `environment` выбирается `team-rtx`. Для другой среды
укажите явно, например `"environment": {"profile": "team-gliclass"}`.
Имя модели не выбирает профиль. Закреплённые пресеты и явные пути сохраняют
свои проверки. Встроенная среда предназначена для точного совпадения lock;
другие профили устанавливаются отдельно по `--setup-env` у run, serve или eval.
Не переносите установленную venv: переносите проверенный lock с его SHA256
и устанавливайте среду по конечному пути до отключения сети. Несовместимый
интерпретатор, порча или небезопасные права требуют устранить причину,
а не отключать проверку. Смена системных требований может потребовать нового образа.

## Личный Pod и два терминала

1. Укажите образ с проверенным digest в поле Container Image в
   [настройках Pod](https://docs.runpod.io/pods/templates/create-custom-template).
   Для приватного образа сначала согласуйте доступ к реестру через штатные
   настройки платформы. Не передавайте пароль в команду запуска или в образ.
2. Подключите [том](https://docs.runpod.io/pods/storage/types) к `/workspace`.
   Volume disk переживает остановку, но не удаление Pod. Для повторного
   создания Pod нужен отдельный network volume. Не полагайтесь на контейнерный диск.
3. Добавьте открытый ключ Ed25519 в аккаунт. В Container Start Command
   укажите `/usr/local/bin/gt-container ssh` (для поля только аргументов CMD:
   `ssh`). Выберите публичный IP и откройте только TCP 22, не HTTP/8000.
   В этом режиме sshd принимает только ключи из `PUBLIC_KEY`, ключи хоста
   создаются при старте. Без открытого ключа запуск прервётся. Для Org Pods
   Runpod не передаёт эту переменную: этот сценарий к ним не применим.
   См. [Full SSH over exposed TCP](https://docs.runpod.io/pods/configuration/use-ssh).
4. Откройте два независимых терминала по команде Connect → SSH over exposed TCP.
   Сверьте отпечаток хоста доверенным способом, в том числе после пересоздания.
   В каждом проверьте `command -v gt`, `gt --help` и перейдите в `/workspace`.
   Активация venv и checkout не нужны. Не выгружайте весь env в профиль shell.

Перед работой на согласованной RTX 5090 проверьте драйвер и реальный том:

```bash
nvidia-smi
cd /workspace
df -h .
id
stat -c '%u %a %n' /workspace
python3.13 - <<'PY'
import os, pathlib, subprocess, tempfile
with tempfile.TemporaryDirectory(dir="/workspace") as tmp:
    p = pathlib.Path(tmp)
    assert p.stat().st_uid == os.getuid() and not p.stat().st_mode & 0o022
    subprocess.run(["python3.13", "-m", "venv", "--without-pip", p/"env"], check=True)
    subprocess.run([p/"env/bin/python", "-I", "-c", "import sys; assert sys.prefix != sys.base_prefix"], check=True)
    import fcntl
    with (p/"lock").open("x") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        assert subprocess.run(["flock", "-n", "-E", "42", p/"lock", "true"]).returncode == 42
    subprocess.run(["flock", "-n", p/"lock", "true"], check=True)
    (p/"old").write_text("old")
    (p/"new").write_text("new")
    os.replace(p/"new", p/"old")
    assert (p/"old").read_text() == "new"
PY
```

Это проверка базовых операций на одном Pod. Подтвердите гарантии атомарного
rename для выбранной ФС и взаимное исключение между всеми реальными писателями.
Проверьте владельца и права родителей кеша, запас под распакованные пакеты,
временные колёса, веса и результаты. При ошибке не используйте том для сред.

Терминал 1, первый запуск с доступом к разрешённым артефактам:

```bash
cd /workspace
mkdir -p plans runs
gt plan protectai/deberta-v3-base-prompt-injection-v2 \
  --revision 90c9989b1a342275dd0d1a95aad283c04e075671 --output plans/example.json
gt run --config plans/example.json --variant baseline --text "When does the library open?"
gt serve --config plans/example.json --variant baseline \
  --load-timeout 1800 --inference-timeout 120 --timeout 150
```

Не перезаписывайте существующий план. При долгой подготовке проверяйте
последний этап и предупреждения в stderr отдельно от JSON в stdout.
`--stall-timeout` ограничивает отсутствие прогресса при активной работе;
он не заменяет сроки загрузки модели, вычисления и HTTP. Дождитесь сообщения
о готовности. Терминал 2:

```bash
cd /workspace
curl -fsS http://127.0.0.1:8000/readyz
curl -fsS http://127.0.0.1:8000/infer -H 'Content-Type: application/json' \
  -d '{"inputs":["When does the library open?"]}' | python3.13 -m json.tool
```

Сравните ответ с `gt run`, включая метки и оценки. Повторите после простоя.
Остановите сервер в первом терминале (Ctrl+C), затем проверьте другую среду:

```bash
gt plan knowledgator/opir-multitask-multilang-v1.0 \
  --revision 1c1d66bd22e0ba93a435c710a9d9499be292cd65 --output plans/opir.json
gt run --config plans/opir.json --variant baseline --text "Example" --setup-env
```

С тем же диском и digest после перезапуска повторите последнюю команду
без `--setup-env` с `HF_HUB_OFFLINE=1`. Проверьте сохранённый lock, отсутствие
установки и скачивания пакетов. Не выдавайте локальный Docker smoke за проверку Pod.

## Перенос без сети

Подготовьте отдельный доверенный каталог `BUNDLE` на машине с Docker. Положите
туда `local.json` (копию исходного baseline-конфига), `data/` целиком с
`manifest.json`, `corpus.jsonl`, индексами, списками ID и всеми файлами из
`files`. Задайте в копии абсолютный `data.path=/workspace/data` и исходный
`data.manifest_sha256` из доверенного источника. Не пересчитывайте эталон
по полученной копии. Сохраните параметры подготовки и бакеты.

Под тем же digest заранее подготовьте среду из lock в конечной точке
монтирования и кеш `huggingface/` с закреплёнными ревизиями метаданных,
tokenizer, SDK и шаблона. Для исполнения нужны веса. При необходимости
перенесите проверенный адаптер, его зависимости или граф ONNX со всеми
внешними файлами; сохраните связи snapshot с blobs. Не переносите токены.

CPU-проверка в чистом контейнере, без checkout. Команды ниже используют Bash.
Отрицательный случай скрывает корпус временным монтированием каталога
данных без этого файла, не изменяя оригинал:

```bash
BUNDLE=/absolute/path/to/bundle
offline=(docker run --rm --network none -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
         -v "$BUNDLE:/workspace")
check_data() {
  "${offline[@]}" "$@" --entrypoint /opt/guardrail-tuner/cli/bin/python "$GT" -I -c '
import json, pathlib
from guardrail_tuner.resources import module
d = json.loads(pathlib.Path("/workspace/local.json").read_text())["data"]
assert d["path"] == "/workspace/data" and len(d["manifest_sha256"]) == 64
module("v4_data").verified(d["path"], d["manifest_sha256"])'
}
check_data
broken=$(mktemp -d)
cp -a "$BUNDLE/data/." "$broken/"
mv "$broken/corpus.jsonl" "$broken/corpus.absent"
if check_data -v "$broken:/workspace/data:ro"; then
  echo 'Ошибка: неполный набор был принят' >&2
  exit 1
fi
"${offline[@]}" "$GT" plan --config /workspace/local.json --output /workspace/offline.json
```

Проверьте, что отказ относится к отсутствующему файлу, а не к ошибке Docker.
Удалите временную копию по правилам хранения данных. Для закрытых данных
создавайте её только в разрешённом хранилище. План не проверяет выполнение.
Только на отдельно согласованной RTX с небольшим допустимым сценарием:

```bash
"${offline[@]}" --gpus all "$GT" eval --config /workspace/offline.json --output /workspace/runs/offline
"${offline[@]}" "$GT" report /workspace/runs/offline
```

Сверьте хеш и источник набора по артефактам запуска. Не меняйте методику
измерений и не делайте вывод об ускорении по интеграционной проверке.

## Сборка и CPU smoke

В чистой ревизии без `dist/container` на Linux/amd64 нужны Git, Python ≥3.11
для скрипта, uv 0.9.10 и Docker с BuildKit. Укажите реальный репозиторий:

```bash
GITHUB_REPOSITORY=owner/repo UV_PYTHON=3.13 bash docker/build.sh
```

Если из локальной сети недоступен `deb.debian.org`, можно явно задать
`DEBIAN_MIRROR=mirror.netcologne.de` перед командой. Нужно [зеркало Debian](https://www.debian.org/mirror/list)
по HTTPS с путями `/debian` и `/debian-security`. Проверка подписей сохраняется.
GitHub Actions использует стандартный источник. Не передавайте URL с учётными данными.

Скрипт собирает wheel через Hatchling, экспортирует зависимости CLI из
`uv.lock` с хешами и тремя дополнениями. В контекст проходят только Dockerfile,
entrypoint, wheel и этот экспорт. Не подставляйте готовые артефакты из чужой
сборки. Модельная среда устанавливается из упакованного `team_rtx.lock.json`
по конечному пути с одноразовым `GT_BUILD_ENV`. В CLI нет отдельного Torch.
Остаются CPython 3.13, venv, pip с `--python`, компилятор и ninja.

На PR и при ручном запуске workflow имеет только чтение репозитория.
В CI перед сборкой требуется 32 GiB свободного места на разделе Docker.
Это запас на скачивание wheels, распаковку и экспорт слоёв, не размер образа.
GitHub указывает [14 GB для стандартной машины](https://docs.github.com/en/actions/reference/runners/github-hosted-runners).
Если места мало, только на одноразовой GitHub-hosted Ubuntu 24.04 скрипт
`docker/ci-space.sh` освобождает место за счёт неиспользуемых Android SDK,
.NET и GHC, останавливаясь при достижении порога. Он не удаляет кеш Docker,
не чистит рабочую копию и не удаляет SDK локально или на self-hosted runner.
Если резерва всё равно не хватает, задача завершается до сборки, без перехода
на платную машину. Перед релизом проверьте обе фазы в Actions → Container →
Run workflow: свободное место после подготовки и успешный offline smoke.

Ориентир для этого lock: в локальной сборке Linux/amd64 на Docker Desktop
с запуском smoke пик прироста занятого места на разделе Docker составил
20,60 GiB (замер свободного места каждые 0,5 с, включая экспорт и первый
запуск; базовый Python-образ уже был в кеше). Это не размер скачивания
и не гарантия, что места на конкретном GitHub runner хватит.

Smoke без сети проверяет обе команды, версию и встроенный профиль с пустым
томом, затем с тем же томом в новом контейнере. Отдельно монтируются только
скрипт wheel smoke и синтетический worker: шесть команд, локальный план,
HTTP на loopback, CPU-фикстура eval и офлайн-отчёт. Это не проверка
дополнительной GPU-среды, реального диска или качества модели.

## Контроль выпуска

Для события `release.published` тег `vX.Y.Z` должен совпадать с версией
проекта и wheel, а коммит тега с SHA события. OCI-метки сохраняют источник,
версию и ревизию. Только задача `release` получает
[`packages: write`](https://docs.github.com/en/actions/tutorials/publish-packages/publish-docker-images).
Она собирает образ и запускает smoke по его ID на одном runner. После успеха
проверяет согласование и [метаданные пакета](https://docs.github.com/en/rest/packages/packages),
отправляет этот ID под единственным тегом версии без `latest` и сверяет digest
из ответа Docker с версией в GHCR. Для первого выпуска личного аккаунта
сверяется только digest удалённого тега через аутентифицированный
`docker buildx imagetools inspect` в том же временном Docker config; это
не проверка метаданных пакета. Видимость автоматически не меняется.

### Первичная настройка владельцем

У личного репозитория настроить environment может
[только владелец](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments).
Для `kekwak/HiveTrace-AutoTune-Guardrails` эти шаги выполняет `kekwak` **до**
публикации релиза:

1. В [Settings → Environments](https://github.com/kekwak/HiveTrace-AutoTune-Guardrails/settings/environments)
   создать `ghcr-release`. Включить Required reviewers с владельцем, запретить
   обход защиты, сохранить. Если включён Prevent self-review, запускать выпуск
   должен другой доверенный участник, чтобы владелец мог подтвердить его.
2. Deployment branches and tags → Selected branches and tags → добавить
   только правило **Tag** `v*.*.*`, без веток. Не подтверждать запуск, пока
   SHA тега не прошёл ревью и проверку в CI.

   Фильтр окружения ограничивает публикацию, но не операции с тегами.
   Если всем участникам с правом записи доверено управление релизными тегами,
   отдельный ruleset не обязателен. Иначе рекомендуем ограничить создание,
   изменение и удаление релизных тегов через **Settings → Rules → Rulesets**.
3. В настройках Packages владельца проверить доступность имени, в том числе
   среди закрытых пакетов. Выбрать имя, например `guardrail-tuner`.
   Добавить три **Environment variables** ниже. Не устанавливать одноимённые
   переменные репозитория и не заводить PAT: workflow использует временный
   токен задачи. Обновлять согласование для каждого коммита выпуска.

Исключите стороннюю запись в пакет:
сериализация задач в репозитории не блокирует изменения из других источников.
Переменные этого окружения:

- `GHCR_PACKAGE` — короткое имя в нижнем регистре без владельца.
- `GHCR_STATE` — `confirmed-free` только после независимой проверки владельцем
  свободного адреса во всём пространстве имён, либо `private:PACKAGE_ID`
  для своего приватного пакета организации, связанного с этим репозиторием.
  Режим `private:PACKAGE_ID` личного аккаунта блокируется до отправки:
  задача не может подтвердить скрытую идентичность пакета.
- `GHCR_APPROVAL` — ровно `ghcr.io/owner/package:vX.Y.Z@COMMIT_SHA STATE`
  с полным SHA и значением `GHCR_STATE`. Не задавайте при неопределённости.

Пример для первого выпуска, только после проверки владельцем:

```text
GHCR_PACKAGE=guardrail-tuner
GHCR_STATE=confirmed-free
GHCR_APPROVAL=ghcr.io/kekwak/guardrail-tuner:vX.Y.Z@COMMIT_SHA confirmed-free
```

Подставьте тег фактической версии из `pyproject.toml` и полный SHA коммита
из `git rev-parse 'vX.Y.Z^{commit}'`. Локальный тестовый снимок для этого
не подходит. До согласования не заполняйте `GHCR_APPROVAL`.

Для первого выпуска на личном аккаунте после проверки `GHCR_APPROVAL`
задача запрашивает только `GET /users/{owner}/packages/container/{name}`.
Она продолжает работу только при HTTP 404 с сообщением `Package not found.`.
Общий `Not Found`, существующий пакет или ошибка API блокируют отправку.
Даже точный ответ 404 не исключает скрытый пакет: до согласования владелец
обязан проверить имя в своих Packages, включая приватные пакеты.

Общий список контейнеров личного аккаунта не запрашивается:
[в диагностике Actions](https://github.com/kekwak/HiveTrace-AutoTune-Guardrails/actions/runs/51961433067)
этот запрос вернул HTTP 400. Для организации при первом выпуске сохраняется
проверка всех страниц списка пакетов. Для уже опубликованных пакетов
по-прежнему проверяются метаданные, версии и теги.

При ошибке GitHub Packages сверяйте операцию в логе: `package lookup` —
запрос одного пакета, `package listing` — список пакетов, `version listing` —
список версий. Для списков указан номер страницы. Сохраните HTTP-статус и
идентификатор запроса GitHub, если он есть. Ответ локального `gh` может
отличаться от ответа в Actions из-за разных прав токенов.

Первый личный выпуск `confirmed-free` разрешён только при
`GITHUB_RUN_ATTEMPT == 1`, включая последнюю проверку перед push. Повторный
запуск блокируется. Даже после ошибки владелец обязан сверить фактическое
состояние GHCR; автоматического повтора нет. После появления `Push receipt`
владелец должен вручную сбросить `GHCR_APPROVAL`. Нельзя обходить отказ новым
релизом или тегом со старым согласованием: сначала сверка GHCR и новое
адресное согласование. Само значение `confirmed-free` не доказывает,
что адрес всё ещё свободен после попытки отправки.

Проверка публикации:

1. Откройте сводку задачи. `Push receipt` содержит версию, SHA и digest,
   для организации и публичного пакета строка `Verified` подтверждает сверку
   метаданных и digest через REST. Первый личный выпуск вместо неё содержит
   `Pending owner manual metadata check before making the package public`.
   Задача сравнивает единственный верхнеуровневый `Digest:` удалённого тега
   с единственным digest ответа push; вложенные платформенные digest не
   подходят. Неоднозначность, несовпадение или ошибка inspect блокируют
   успех, сохраняя уже записанный receipt. Даже успешная сверка digest
   оставляет ручную проверку владельца, идентичности пакета, привязки
   репозитория, приватной видимости и всех версий/тегов обязательной до
   открытия пакета. После ошибки
   отправки или сверки тег уже может существовать. Не перезапускайте задачу
   вслепую: проверьте пакет, владельца, видимость, тег и digest вручную,
   даже если receipt не появился (ответ push мог потеряться).
   Задача не повторяет отправку и не удаляет тег. Если API показывает,
   что тег уже занят, задача блокирует публикацию. При первом выпуске
   на личном аккаунте API может не показать скрытый пакет, поэтому до
   согласования владелец должен вручную убедиться, что имя пакета свободно.
   Для изменённого образа нужна новая версия.
2. Проверить, что [пакет приватный](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry).
   Проверить историю и **все** слои локально, включая удалённые позднее файлы:
   `docker history --no-trunc`, `docker image inspect`, архив `docker image save`.
   Проверить отсутствие ключей, токенов, весов, частных записей, кешей и
   результатов. Не отправлять дампы или слои в сторонние сервисы.
3. Проверить все версии и теги пакета, затем запустить именно этот приватный
   digest на согласованной RTX по сценарию выше. При неполной проверке,
   отсутствии разрешения или ошибке оставить пакет приватным.
4. Только владелец вручную открывает **весь пакет**. По
   [правилам GitHub](https://docs.github.com/en/packages/learn-github-packages/configuring-a-packages-access-control-and-visibility)
   вернуть публичный пакет в приватный режим нельзя. На чистой машине без
   учётных данных проверить `docker pull "$GT"` по тому же digest.
5. Для последующих публичных выпусков все проверки провести **до** отправки,
   указать `GHCR_STATE=public:PACKAGE_ID:sha256:REVIEWED_DIGEST` с ранее
   проверенным приватным digest из этого пакета. Для отката указать в Pod
   предыдущий проверенный `ghcr.io/owner/package@sha256:PREVIOUS_DIGEST`,
   подключить совместимый том и повторить smoke. Не двигать старые теги.
