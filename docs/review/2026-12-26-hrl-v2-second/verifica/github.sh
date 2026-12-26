#!/usr/bin/env bash
set -eu
gh repo view --json visibility
gh pr view 93 --json headRefOid,headRefName
gh pr view 119 --json mergedAt,comments,reviews --jq '{mergedAt,reviews:[.reviews[].state],signoff:[.comments[]|select(.body|contains("Sign-off of the author"))|{createdAt,url,body}]}'
for tag in m1-campaign-2026-12-18 m1-replica-a9-2026-12-25 exec-study-2026-12-25; do
    gh release view "$tag" --json tagName,isPrerelease,publishedAt
done
