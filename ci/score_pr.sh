#!/usr/bin/env bash
# Score what a pull request adds or changes. Called by .github/workflows/score.yml.
# Inputs (env): BASE_SHA, PR_NUMBER. Output: report/report.md, report/failed if something is wrong.
set -uo pipefail
mkdir -p report
printf '%s' "${PR_NUMBER:-}" > report/pr_number
R=report/report.md

changed=$(git diff --name-only --diff-filter=AM "$BASE_SHA"...HEAD)
models=()
exps=()
while IFS= read -r f; do
  [[ "$f" =~ ^models/[a-z0-9_]+\.py$ ]] && models+=("$f")
  [[ "$f" =~ ^experiments/[a-z0-9_]+\.py$ ]] && exps+=("$f")
done <<< "$changed"

{
  echo "## smogbench: автоматическая оценка"
  echo
  echo "Данные: снимок \`data-v1\`, контрольные суммы совпали. Тестовый период: с 2024-02-05."
  echo "Код из PR запущен без секретов и без прав записи."
  echo
} > "$R"

if [ ${#models[@]} -gt 0 ]; then
  echo "### Модели из этого PR" >> "$R"
  echo >> "$R"
  if smogbench score "${models[@]}" --no-save --report report/models.md > report/models.log 2>&1; then
    cat report/models.md >> "$R"
    {
      echo
      echo "Формат ячейки: MAE · поймано дней со смогом · ложные тревоги · 95% интервал разницы MAE"
      echo "с «завтра как сегодня» (если весь интервал ниже нуля, модель точнее этого правила)."
      echo "Чтобы модель попала в [таблицу результатов](../blob/main/LEADERBOARD.md), закоммитьте результат:"
      echo "\`smogbench score ${models[*]}\` (обновит \`results/\` и \`LEADERBOARD.md\`)."
    } >> "$R"
  else
    { echo "Модель упала:"; echo '```'; tail -n 30 report/models.log; echo '```'; } >> "$R"
    touch report/failed
  fi
  echo >> "$R"
fi

if [ ${#exps[@]} -gt 0 ]; then
  echo "### Эксперименты из этого PR" >> "$R"
  echo >> "$R"
  for e in "${exps[@]}"; do
    json="${e%.py}.json"
    if python "$e" > report/exp.log 2>&1; then
      if [ ! -f "$json" ]; then
        echo "- \`$e\`: запустился, но не записал \`$json\`" >> "$R"
        touch report/failed
      elif git diff --quiet -- "$json" && git ls-files --error-unmatch "$json" > /dev/null 2>&1; then
        echo "- \`$e\`: воспроизводится, \`$json\` совпадает с закоммиченным" >> "$R"
      else
        echo "- \`$e\`: результат **не совпадает** с закоммиченным \`$json\` (или файл не закоммичен):" >> "$R"
        { echo '```diff'; git diff -- "$json" | head -n 60; echo '```'; } >> "$R"
        touch report/failed
      fi
      { echo "<details><summary>$json</summary>"; echo; echo '```json'; head -c 6000 "$json"; echo; echo '```'
        echo "</details>"; } >> "$R"
    else
      { echo "- \`$e\`: упал"; echo '```'; tail -n 30 report/exp.log; echo '```'; } >> "$R"
      touch report/failed
    fi
  done
  echo >> "$R"
fi

echo "### Воспроизводимость сохранённых результатов" >> "$R"
echo >> "$R"
if smogbench verify-results --report report/verify.md > report/verify.log 2>&1; then
  cat report/verify.md >> "$R"
else
  if [ -f report/verify.md ]; then cat report/verify.md >> "$R"; else tail -n 30 report/verify.log >> "$R"; fi
  touch report/failed
fi

if [ -f report/failed ]; then
  printf '\n**Итог: есть проблемы, см. выше.**\n' >> "$R"
else
  printf '\n**Итог: всё воспроизводится.**\n' >> "$R"
fi
cat "$R"
