<script setup lang="ts">
import { computed, nextTick, ref } from "vue";
import {
  buildQuickFill,
  copyWithToast,
  loadClients,
  rewriteClientOrigin,
  store,
} from "../composables/useConsoleStore";
import { t } from "../i18n";
import QuickFillList from "./QuickFillList.vue";

const copiedBtn = ref<string | null>(null);
let copyTimer: ReturnType<typeof setTimeout> | null = null;
const tabRefs = ref<HTMLButtonElement[]>([]);

const clients = computed(() => store.clientsData?.clients || []);
const activeClient = computed(
  () => clients.value.find((c) => c.id === store.activeClientId) || clients.value[0] || null
);

const snippetText = computed(() => rewriteClientOrigin(activeClient.value?.snippet));
const envText = computed(() =>
  rewriteClientOrigin(store.envShell === "ps" ? activeClient.value?.env_ps : activeClient.value?.env_sh)
);

function selectTab(id: string, focusIt = false): void {
  store.activeClientId = id;
  if (focusIt) {
    nextTick(() => {
      const idx = clients.value.findIndex((c) => c.id === id);
      const btn = tabRefs.value[idx];
      btn?.scrollIntoView?.({ block: "nearest", inline: "nearest" });
      btn?.focus();
    });
  }
}

function onTabKeydown(e: KeyboardEvent, idx: number): void {
  const len = clients.value.length;
  if (!len) return;
  let nextIdx = -1;
  if (e.key === "ArrowRight") nextIdx = (idx + 1) % len;
  else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + len) % len;
  else if (e.key === "Home") nextIdx = 0;
  else if (e.key === "End") nextIdx = len - 1;
  if (nextIdx >= 0) {
    e.preventDefault();
    selectTab(clients.value[nextIdx].id, true);
  }
}

async function copyPiece(key: string, text: string, msg?: string): Promise<void> {
  const ok = await copyWithToast(text, msg);
  if (!ok) return;
  copiedBtn.value = key;
  if (copyTimer) clearTimeout(copyTimer);
  copyTimer = setTimeout(() => {
    copiedBtn.value = null;
    copyTimer = null;
  }, 1400);
}
</script>

<template>
  <section id="page-clients" class="card view-enter">
    <div class="card-head">
      <div>
        <h2>{{ t("clients.title") }}</h2>
        <p>{{ t("clients.subtitle") }}</p>
      </div>
      <div class="row">
        <label
          v-if="store.isRemoteOrigin"
          id="wrapPublicOrigin"
          class="switch-label"
          :title="t('clients.publicOriginTitle')"
        >
          <input
            id="chkPublicOrigin"
            type="checkbox"
            role="switch"
            switch
            :checked="store.usePublicOrigin"
            @change="store.usePublicOrigin = ($event.target as HTMLInputElement).checked"
          />
          <span>{{ t("clients.publicOriginLabel") }}</span>
        </label>
        <button id="btnRefreshClients" type="button" class="btn btn-ghost btn-sm" @click="loadClients({ showError: true })">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M21 12a9 9 0 1 1-2.64-6.36" />
            <polyline points="21 3 21 9 15 9" />
          </svg>
          <span>{{ t("common.refresh") }}</span>
        </button>
      </div>
    </div>

    <div id="clientTablist" class="tablist" role="tablist" :aria-label="t('clients.tablistAria')">
      <button
        v-for="(c, idx) in clients"
        :key="c.id"
        :id="`tab-${c.id}`"
        ref="tabRefs"
        type="button"
        class="tab-btn"
        role="tab"
        :aria-selected="activeClient?.id === c.id ? 'true' : 'false'"
        :tabindex="activeClient?.id === c.id ? 0 : -1"
        :data-cid="c.id"
        @click="selectTab(c.id, false)"
        @keydown="onTabKeydown($event, idx)"
      >{{ c.label }}</button>
    </div>

    <div
      id="clientPanel"
      :key="activeClient?.id || 'empty'"
      class="panel-fade"
      role="tabpanel"
      :aria-labelledby="activeClient ? `tab-${activeClient.id}` : undefined"
    >
      <div class="qf-strip">
        <div class="qf-head">
          <span class="qf-head-title">
            <span>{{ t("clients.qfTitle") }}</span>
            <span id="clQfBadge" class="qf-target-label">{{ activeClient?.label || "DeepSeek Harness" }}</span>
          </span>
          <button
            id="btnClCopyAll"
            type="button"
            class="btn btn-soft-primary btn-sm"
            :data-copied="copiedBtn === 'all' ? 'true' : undefined"
            @click="copyPiece('all', buildQuickFill(activeClient?.id || 'dsh').fullText, t('store.copiedAll'))"
          >{{ copiedBtn === "all" ? t("common.copied") : t("overview.copyAll") }}</button>
        </div>
        <QuickFillList :client-id="activeClient?.id || 'dsh'" list-id="clQuickFill" />
      </div>

      <div class="card-body">
        <div class="between" style="margin-bottom:12px;">
          <div>
            <strong id="clTitle" style="font-size:15px;">{{ activeClient?.label || "—" }}</strong>
            <span id="clSub" class="ctrl-hint" style="margin-left:8px;">{{ activeClient?.subtitle || "" }}</span>
          </div>
          <span id="clFileHint" class="mono ctrl-hint">
            {{ activeClient?.file_hint ? t("clients.targetFile", { path: activeClient.file_hint }) : "" }}
          </span>
        </div>

        <div class="split-2">
          <div>
            <div class="between" style="margin-bottom:8px;">
              <span class="ctrl-label">{{ t("clients.snippetTitle") }}</span>
              <button
                type="button"
                class="btn btn-sm"
                :data-copied="copiedBtn === 'snippet' ? 'true' : undefined"
                @click="copyPiece('snippet', snippetText)"
              >{{ copiedBtn === "snippet" ? t("common.copied") : t("clients.copySnippet") }}</button>
            </div>
            <pre id="clSnippet" class="code-box">{{ snippetText }}</pre>
          </div>
          <div>
            <div class="between" style="margin-bottom:8px;">
              <span class="ctrl-label">{{ t("clients.envTitle") }}</span>
              <div class="row">
                <div class="seg" role="radiogroup" :aria-label="t('clients.shellAria')">
                  <label class="seg-item">
                    <input
                      type="radio"
                      name="envShell"
                      value="sh"
                      :checked="store.envShell === 'sh'"
                      @change="store.envShell = 'sh'"
                    />
                    <span>Bash / Zsh</span>
                  </label>
                  <label class="seg-item">
                    <input
                      type="radio"
                      name="envShell"
                      value="ps"
                      :checked="store.envShell === 'ps'"
                      @change="store.envShell = 'ps'"
                    />
                    <span>PowerShell</span>
                  </label>
                </div>
                <button
                  type="button"
                  class="btn btn-sm"
                  :data-copied="copiedBtn === 'env' ? 'true' : undefined"
                  @click="copyPiece('env', envText)"
                >{{ copiedBtn === "env" ? t("common.copied") : t("clients.copyCmd") }}</button>
              </div>
            </div>
            <pre id="clEnv" class="code-box">{{ envText }}</pre>
            <p id="clNotes" class="ctrl-hint" style="margin:10px 0 0;">{{ activeClient?.notes || "" }}</p>
          </div>
        </div>
      </div>
    </div>
  </section>
</template>
