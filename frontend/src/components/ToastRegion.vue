<script setup lang="ts">
import { dismissToast, pauseToast, resumeToast, store } from "../composables/useConsoleStore";
import { t } from "../i18n";
</script>

<template>
  <div id="toastRegion" class="toast-region" role="region" :aria-label="t('common.systemNotifications')">
    <div
      v-for="item in store.toasts"
      :key="item.id"
      class="toast-item"
      :class="item.kind"
      :data-closing="item.closing ? '' : undefined"
      @pointerenter="pauseToast(item.id)"
      @pointerleave="resumeToast(item.id)"
      @focusin="pauseToast(item.id)"
      @focusout="resumeToast(item.id)"
    >
      <span class="toast-icon" aria-hidden="true">
        <svg v-if="item.kind === 'ok'" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
          <polyline points="20 6 9 17 4 12" />
        </svg>
        <svg v-else-if="item.kind === 'warn'" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
          <line x1="12" y1="9" x2="12" y2="13" />
          <line x1="12" y1="17" x2="12.01" y2="17" />
        </svg>
        <svg v-else-if="item.kind === 'err'" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
          <line x1="18" y1="6" x2="6" y2="18" />
          <line x1="6" y1="6" x2="18" y2="18" />
        </svg>
        <svg v-else width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
          <circle cx="12" cy="12" r="10" />
          <line x1="12" y1="16" x2="12" y2="12" />
          <line x1="12" y1="8" x2="12.01" y2="8" />
        </svg>
      </span>
      <span class="toast-msg">{{ item.msg }}</span>
      <button type="button" class="toast-close" :aria-label="t('common.closeNotification')" @click="dismissToast(item.id)">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <line x1="18" y1="6" x2="6" y2="18" />
          <line x1="6" y1="6" x2="18" y2="18" />
        </svg>
      </button>
      <span
        v-if="item.duration > 0"
        class="toast-bar"
        :style="{ '--toast-dur': `${item.duration}ms` }"
        aria-hidden="true"
      ></span>
    </div>
  </div>
  <p class="sr-only">{{ t("common.srNotificationRegion") }}</p>
  <div id="srLive" class="sr-only" aria-live="polite"></div>
</template>
