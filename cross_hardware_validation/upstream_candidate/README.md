# Decision on a production change

No candidate passed the full production gates. The [assessment](../upstream_assessment.md) ranks the alternatives. Keep the [native boundary experiment](../../implicit_grouping/patches/native-boundary.patch) as an experimental control. A defensible next test would change only the direct-versus-grouped decision where Triton is already the chosen backend, with a new pretrained model and neighboring token counts. There is no draft performance PR or upstream submission.
