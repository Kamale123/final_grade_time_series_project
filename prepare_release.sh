#!/usr/bin/env bash
set -e
rm -rf dist || true
mkdir -p dist
zip -r dist/final_grade_submission.zip . -x .git/* data/* models/*
echo "Created dist/final_grade_submission.zip"
