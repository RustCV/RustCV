import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import sitemap from '@astrojs/sitemap';

export default defineConfig({
  site: 'https://rustcv.org',
  integrations: [
    starlight({
      title: 'RustCV',
      description: 'Modern, zero-copy computer vision framework for the Rust era.',
      logo: {
        src: './src/assets/logo.png',
        alt: 'RustCV Logo',
      },
      favicon: '/favicon.png',
      defaultLocale: 'root',
      locales: {
        root: {
          label: 'English',
          lang: 'en',
        },
        zh: {
          label: '简体中文',
          lang: 'zh-CN',
        },
      },
      social: {
        github: 'https://github.com/RustCV/RustCV',
        discord: 'https://discord.gg/HkskXFgWAE',
      },
      editLink: {
        baseUrl: 'https://github.com/RustCV/RustCV/edit/main/website/',
      },
      head: [
        {
          tag: 'meta',
          attrs: {
            property: 'og:image',
            content: 'https://rustcv.org/og-image.png',
          },
        },
        {
          tag: 'meta',
          attrs: {
            name: 'twitter:card',
            content: 'summary_large_image',
          },
        },
        {
          tag: 'meta',
          attrs: {
            name: 'twitter:image',
            content: 'https://rustcv.org/og-image.png',
          },
        },
      ],
      customCss: ['./src/styles/custom.css'],
      sidebar: [
        {
          label: 'Getting Started',
          translations: { 'zh-CN': '快速开始' },
          items: [
            { slug: 'guides/introduction' },
            { slug: 'guides/installation' },
            { slug: 'guides/quick-start' },
          ],
        },
        {
          label: 'Core Guides',
          translations: { 'zh-CN': '核心指南' },
          items: [
            { slug: 'guides/videocapture' },
            { slug: 'guides/zero-copy-camera' },
            { slug: 'guides/pixel-formats' },
            { slug: 'guides/mat-drawing-highgui' },
          ],
        },
        {
          label: 'Architecture & Platforms',
          translations: { 'zh-CN': '架构与平台' },
          items: [
            { slug: 'architecture/overview' },
            { slug: 'platforms/linux-v4l2' },
            { slug: 'platforms/macos-avf' },
            { slug: 'platforms/windows-msmf' },
          ],
        },
        {
          label: 'Testing & Reference',
          translations: { 'zh-CN': '测试与参考' },
          items: [
            { slug: 'testing/simulation' },
            { slug: 'reference/changelog' },
            { slug: 'reference/contributing' },
          ],
        },
      ],
    }),
    sitemap(),
  ],
});
