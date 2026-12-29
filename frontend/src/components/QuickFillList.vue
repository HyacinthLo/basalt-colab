<script setup lang="ts">
import { computed, ref } from "vue";
import { buildQuickFill, copyWithToast, store } from "../composables/useConsoleStore";
import { t } from "../i18n";

const props = defineProps<{
  clientId: string;
  listId?: string;
}>();

const copiedKey = ref<string | null>(null);
let copyTimer: ReturnType<typeof setTimeout> | null = null;

const qf = computed(() => buildQuickFill(props.clientId));
const keyDisplay = computed(() => (store.keyRevealed ? qf.value.apiKey || "—" : qf.value.maskedKey));
const toggleLabel = computed(() => (store.keyRevealed ? t("common.hide") : t("common.show")));

async function copyField(field: string, value: string): Promise<void> {
  const ok = await copyWithToast(value);
  if (!ok) return;
  copiedKey.value = field;
  if (copyTimer) clearTimeout(copyTimer);
  copyTimer = setTimeout(() => {
    copiedKey.value = null;
    copyTimer = null;
  }, 1400);
}
</script>

<template>
  <dl :id="listId" class="qf-list">
    <div class="qf-row">
      <dt class="qf-k">{{ t("qf.apiType") }}</dt>
      <dd class="qf-dd">
        <span class="qf-v">{{ qf.apiType }}</span>
        <div class="qf-actions">
          <button
            type="button"
            class="btn btn-ghost btn-sm"
            :data-copied="copiedKey === 'apiType' ? 'true' : undefined"
            :aria-label="t('qf.copyApiType')"
            @click="copyField('apiType', qf.apiType)"
          >{{ copiedKey === "apiType" ? t("common.copied") : t("common.copy") }}</button>
        </div>
      </dd>
    </div>

    <div class="qf-row">
      <dt class="qf-k">{{ t("qf.baseUrl") }}</dt>
      <dd class="qf-dd">
        <span class="qf-v is-url">{{ qf.baseUrl }}</span>
        <div class="qf-actions">
          <button
            type="button"
            class="btn btn-ghost btn-sm"
            :data-copied="copiedKey === 'baseUrl' ? 'true' : undefined"
            :aria-label="t('qf.copyBaseUrl')"
            @click="copyField('baseUrl', qf.baseUrl)"
          >{{ copiedKey === "baseUrl" ? t("common.copied") : t("common.copy") }}</button>
        </div>
      </dd>
    </div>

    <div class="qf-row">
      <dt class="qf-k">{{ t("qf.apiKey") }}</dt>
      <dd class="qf-dd">
        <span class="qf-v">{{ keyDisplay }}</span>
        <div class="qf-actions">
          <button
            type="button"
            class="btn btn-ghost btn-sm"
            :aria-label="t('qf.toggleKeyAria', { label: toggleLabel })"
            @click="store.keyRevealed = !store.keyRevealed"
          >{{ toggleLabel }}</button>
          <button
            type="button"
            class="btn btn-ghost btn-sm"
            :data-copied="copiedKey === 'apiKey' ? 'true' : undefined"
            :aria-label="t('qf.copyApiKey')"
            @click="copyField('apiKey', qf.apiKey)"
          >{{ copiedKey === "apiKey" ? t("common.copied") : t("common.copy") }}</button>
        </div>
      </dd>
    </div>

    <div class="qf-row">
      <dt class="qf-k">{{ t("qf.modelId") }}</dt>
      <dd class="qf-dd">
        <span class="qf-v">{{ qf.model }}</span>
        <div class="qf-actions">
          <button
            type="button"
            class="btn btn-ghost btn-sm"
            :data-copied="copiedKey === 'model' ? 'true' : undefined"
            :aria-label="t('qf.copyModelId')"
            @click="copyField('model', qf.model)"
          >{{ copiedKey === "model" ? t("common.copied") : t("common.copy") }}</button>
        </div>
      </dd>
    </div>

    <div class="qf-row">
      <dt class="qf-k">{{ t("qf.ctxMaxOut") }}</dt>
      <dd class="qf-dd">
        <span class="qf-v tabular">{{ qf.ctxOutText }}</span>
        <div class="qf-actions">
          <button
            type="button"
            class="btn btn-ghost btn-sm"
            :disabled="!qf.maxCtx"
            :data-copied="copiedKey === 'maxCtx' ? 'true' : undefined"
            :aria-label="t('qf.copyCtx')"
            @click="copyField('maxCtx', qf.maxCtx ? String(qf.maxCtx) : '')"
          >{{ copiedKey === "maxCtx" ? t("common.copied") : t("qf.copyCtxBtn") }}</button>
          <button
            type="button"
            class="btn btn-ghost btn-sm"
            :disabled="!qf.maxOut"
            :data-copied="copiedKey === 'maxOut' ? 'true' : undefined"
            :aria-label="t('qf.copyOut')"
            @click="copyField('maxOut', qf.maxOut ? String(qf.maxOut) : '')"
          >{{ copiedKey === "maxOut" ? t("common.copied") : t("qf.copyOutBtn") }}</button>
        </div>
      </dd>
    </div>
  </dl>
</template>
