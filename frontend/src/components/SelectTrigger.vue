<script setup lang="ts">
import { locale } from "../i18n";
import { SUPPORTS_BASE_SELECT } from "../utils/dom";
</script>

<template>
  <button v-if="SUPPORTS_BASE_SELECT" type="button" class="select-btn">
    <selectedcontent :key="locale" class="select-val"></selectedcontent>
    <svg
      class="select-chevron"
      width="15"
      height="15"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      stroke-width="2.1"
      stroke-linecap="round"
      stroke-linejoin="round"
      aria-hidden="true"
    >
      <path d="m6 9 6 6 6-6" />
    </svg>
  </button>
</template>
