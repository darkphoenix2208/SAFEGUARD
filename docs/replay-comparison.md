# Compare replay benchmark runs

Run the same replay suite twice on the same host, keeping the media and model files
fixed. Redirect stdout from each run to a JSON file. The suite may return a failure
status for missed events or unexpected alerts while producing a valid report.

    python compare_replays.py baseline.json candidate.json

The comparison checks the replay manifest hash, recorded environment, replay names
and frame counts. Keep the media and model versions in your experiment notes since
the manifest hash covers labels and configuration references, not the media bytes.
Lower missed and unexpected counts are better, and a negative FPS change is a
throughput regression. Existing suite reports need to be regenerated for comparison.
