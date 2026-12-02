#!/usr/bin/env bash
set -euo pipefail

API=${API:-http://localhost:8000}
USER_ID=${USER_ID:-demo-$(date +%s)}
BASE="$API/v1/users/$USER_ID"
N=0

bold=$'\e[1m'
dim=$'\e[2m'
green=$'\e[32m'
red=$'\e[31m'
reset=$'\e[0m'

wait_for_job() {
  local turn_id=$1 status=""
  for _ in $(seq 1 60); do
    status=$(docker compose exec -T db psql -U smriti -d smriti -tAc \
      "SELECT status FROM extraction_jobs WHERE turn_id = $turn_id")
    [[ $status == done || $status == dead ]] && return 0
    sleep 0.5
  done
  echo "job for turn $turn_id did not finish (status: ${status:-none})" >&2
  exit 1
}

say() {
  N=$((N + 1))
  local text=$1 body turn_id
  body=$(jq -nc --arg id "m$N" --arg text "$text" --arg at "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    '{external_id: $id, role: "user", text: $text, sent_at: $at}')
  printf '%s> %s%s\n' "$bold" "$text" "$reset"
  turn_id=$(curl -sf -X POST "$BASE/turns" -H 'content-type: application/json' -d "$body" | jq .id)
  wait_for_job "$turn_id"
}

memories() {
  curl -sfG "$BASE/memories/search" --data-urlencode "q=$1" --data-urlencode "k=${2:-10}"
}

show_all() {
  local items
  items=$(memories "everything about me" | jq -r '.items[] | "  \(.kind): \(.content)"')
  if [[ -z $items ]]; then
    printf '%s  (nothing saved)%s\n' "$dim" "$reset"
  else
    printf '%s%s%s\n' "$green" "$items" "$reset"
  fi
}

step() {
  printf '\n%s# %s%s\n' "$dim" "$1" "$reset"
}

step "remember"
say "main Gurgaon mein rehti hoon, ek fintech startup mein backend karti hoon"
show_all

step "supersede: the old city drops out of search"
say "ab main Pune mein rehti hoon, last week shift hui"
show_all

step "skip passing moods"
before=$(memories "everything about me" | jq '.items | length')
say "aaj bahut thak gayi hoon yaar"
after=$(memories "everything about me" | jq '.items | length')
printf '%s  memories: %s -> %s%s\n' "$dim" "$before" "$after" "$reset"

step "search"
printf '%s? where do i live%s\n' "$bold" "$reset"
memories "where do i live" 1 | jq -r '.items[] | "  \(.content)  (score \(.score * 100 | round / 100))"' |
  sed "s/^/$green/;s/$/$reset/"

step "forget"
mid=$(memories "where do i live" 1 | jq '.items[0].id')
code=$(curl -s -o /dev/null -w '%{http_code}' -X DELETE "$BASE/memories/$mid")
printf '  DELETE memory %s -> %s\n' "$mid" "$code"
code=$(curl -s -o /dev/null -w '%{http_code}' "$BASE/memories/$mid")
printf '  GET    memory %s -> %s%s Gone%s\n' "$mid" "$red" "$code" "$reset"
