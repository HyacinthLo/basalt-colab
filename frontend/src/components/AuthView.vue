<script setup lang="ts">
import { nextTick, onMounted, ref } from "vue";
import { loginWithKey, store } from "../composables/useConsoleStore";
import { localeToggleText, t, toggleLocale } from "../i18n";

const keyInput = ref("");
const showKey = ref(false);
const inputRef = ref<HTMLInputElement | null>(null);

onMounted(() => {
  nextTick(() => inputRef.value?.focus());
});

async function onSubmit(): Promise<void> {
  await loginWithKey(keyInput.value);
}
</script>

<template>
  <div id="authView" class="auth-shell">
    <div class="auth-card">
      <div class="between" style="margin-bottom:6px;">
        <div class="auth-brand" style="margin-bottom:0;">
          <svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true">
            <rect width="24" height="24" rx="6" fill="var(--primary)" />
            <path d="M12 5.5L18 9v6l-6 3.5L6 15V9l6-3.5Z" stroke="#fff" stroke-width="1.8" stroke-linejoin="round" />
            <path d="M12 12l6-3M12 12v6.5M12 12L6 9" stroke="#fff" stroke-width="1.6" stroke-linejoin="round" />
          </svg>
          <h1 class="auth-title">basalt-colab · Control Console</h1>
        </div>
        <button
          id="btnAuthLocale"
          type="button"
          class="btn btn-ghost btn-sm"
          :title="t('locale.switchTitle')"
          :aria-label="t('locale.switchTitle')"
          @click="toggleLocale"
        >{{ localeToggleText }}</button>
      </div>
      <p class="auth-sub">
        {{ t("auth.subPrefix") }}<code>basalt-colab status</code>{{ t("auth.subOr") }}<code>basalt-colab console</code>{{ t("auth.subSuffix") }}<code>localStorage</code>{{ t("auth.subEnd") }}
      </p>
      <form id="authForm" @submit.prevent="onSubmit">
        <div class="auth-field">
          <label for="authKeyInput">{{ t("auth.keyLabel") }}</label>
          <div class="input-action-wrap">
            <input
              id="authKeyInput"
              ref="inputRef"
              v-model="keyInput"
              name="api_key"
              class="input mono"
              :type="showKey ? 'text' : 'password'"
              placeholder="sk-ds41-..."
              autocomplete="current-password"
              autocorrect="off"
              autocapitalize="none"
              spellcheck="false"
              required
            />
            <button
              type="button"
              class="input-action-btn"
              :aria-pressed="showKey ? 'true' : 'false'"
              :aria-label="showKey ? t('auth.hideKey') : t('auth.showKey')"
              :title="showKey ? t('auth.hideKey') : t('auth.showKey')"
              @click="showKey = !showKey"
            >
              <svg v-if="!showKey" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z" />
                <circle cx="12" cy="12" r="3" />
              </svg>
              <svg v-else width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94" />
                <path d="M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19" />
                <line x1="1" y1="1" x2="23" y2="23" />
              </svg>
            </button>
          </div>
        </div>
        <button type="submit" class="btn btn-primary" style="width:100%;">{{ t("auth.connect") }}</button>
      </form>
      <p id="authErr" class="auth-err" role="alert">{{ store.authError }}</p>
    </div>
  </div>
</template>
