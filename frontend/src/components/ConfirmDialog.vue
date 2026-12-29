<script setup lang="ts">
import { nextTick, onMounted, onUnmounted, ref, watch } from "vue";
import { activeConfirm, resolveConfirm } from "../composables/useConsoleStore";
import { t } from "../i18n";
import { attachBackdropFallback, closeTopLayer } from "../utils/dom";

const dlgRef = ref<HTMLDialogElement | null>(null);
const okBtnRef = ref<HTMLButtonElement | null>(null);
const cancelBtnRef = ref<HTMLButtonElement | null>(null);
let detachBackdrop: (() => void) | null = null;

function finish(val: boolean): void {
  const req = activeConfirm.value;
  if (!req) return;
  const dlg = dlgRef.value;
  if (dlg) {
    dlg.returnValue = "";
    if (dlg.open) void closeTopLayer(dlg);
  }
  resolveConfirm(req.token, val);
}

watch(activeConfirm, async (req) => {
  const dlg = dlgRef.value;
  if (!dlg) return;
  if (req) {
    delete dlg.dataset.closing;
    dlg.returnValue = "";
    if (dlg.open) dlg.close();
    await nextTick();
    dlg.showModal();
    (req.danger ? cancelBtnRef.value : okBtnRef.value)?.focus();
  } else if (dlg.open) {
    void closeTopLayer(dlg);
  }
});

onMounted(() => {
  if (dlgRef.value) {
    detachBackdrop = attachBackdropFallback(dlgRef.value, () => finish(false));
  }
});

onUnmounted(() => {
  detachBackdrop?.();
});
</script>

<template>
  <dialog
    id="confirmDlg"
    ref="dlgRef"
    class="confirm-dlg"
    closedby="any"
    aria-labelledby="dlgTitle"
    aria-describedby="dlgDesc"
    @cancel.prevent="finish(false)"
    @close="finish(false)"
  >
    <div class="dlg-body">
      <div id="dlgIcon" class="dlg-icon" :class="{ info: activeConfirm && !activeConfirm.danger }" aria-hidden="true">
        <svg
          v-if="!activeConfirm || activeConfirm.danger"
          width="20"
          height="20"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          stroke-width="2"
          stroke-linecap="round"
          stroke-linejoin="round"
        >
          <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
          <line x1="12" y1="9" x2="12" y2="13" />
          <line x1="12" y1="17" x2="12.01" y2="17" />
        </svg>
        <svg
          v-else
          width="20"
          height="20"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          stroke-width="2"
          stroke-linecap="round"
          stroke-linejoin="round"
        >
          <circle cx="12" cy="12" r="10" />
          <line x1="12" y1="16" x2="12" y2="12" />
          <line x1="12" y1="8" x2="12.01" y2="8" />
        </svg>
      </div>
      <div class="dlg-content">
        <h1 id="dlgTitle">{{ activeConfirm?.title || t("common.confirmAction") }}</h1>
        <p id="dlgDesc">{{ activeConfirm?.desc || "" }}</p>
      </div>
      <button id="dlgClose" type="button" class="dlg-x" :aria-label="t('common.closeDialog')" @click="finish(false)">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true">
          <line x1="18" y1="6" x2="6" y2="18" />
          <line x1="6" y1="6" x2="18" y2="18" />
        </svg>
      </button>
    </div>
    <div class="dlg-foot">
      <button id="dlgCancel" ref="cancelBtnRef" type="button" class="btn btn-sm" autofocus @click="finish(false)">
        {{ activeConfirm?.cancelText || t("common.cancel") }}
      </button>
      <button
        id="dlgOk"
        ref="okBtnRef"
        type="button"
        :class="activeConfirm && !activeConfirm.danger ? 'btn btn-primary btn-sm' : 'btn btn-danger btn-sm'"
        @click="finish(true)"
      >
        {{ activeConfirm?.okText || t("common.confirm") }}
      </button>
    </div>
  </dialog>
</template>
